"""Geometry reader for this single-part, untransformed Abaqus Hex8 model.

Material, BC and NN loading are defined in Main_DeepFEM_Plasticity.py; Abaqus
increment controls are not training controls. Unknown element types, instance
transforms, includes and multi-part meshes are rejected, never silently used.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import numpy as np


@dataclass
class Mesh:
    points: np.ndarray
    cells: np.ndarray
    node_labels: np.ndarray
    element_labels: np.ndarray
    nsets: dict
    sha256: str


def read_hex8(path):
    data = Path(path).read_bytes()
    lines = data.decode('utf-8-sig').splitlines()
    nodes, elements, sets = {}, {}, {}
    mode, options, flags = '', {}, set()
    parts = instances = 0
    for lineno, line in enumerate(lines, start=1):
        line = line.strip()
        if not line or line.startswith('**'):
            continue
        if line.startswith('*'):
            fields = [s.strip().upper() for s in line[1:].split(',')]
            mode, options, flags = fields[0], {}, set()
            for f in fields[1:]:
                if '=' in f:
                    k, v = f.split('=', 1)
                    options[k.strip()] = v.strip()
                else:
                    flags.add(f)
            if mode in ('INCLUDE', 'SYSTEM', 'TRANSFORM'):
                raise ValueError(f"Unsupported *{mode} at line {lineno}")
            if mode == 'PART':
                parts += 1
            if mode == 'INSTANCE':
                instances += 1
            if parts > 1 or instances > 1:
                raise ValueError("Reader supports one part and one untransformed instance")
            if mode == 'ELEMENT' and options.get('TYPE') not in ('C3D8', 'C3D8R'):
                raise ValueError("Only C3D8/C3D8R connectivity is supported; solver always uses 8-GP B-bar")
            continue
        fields = [s.strip() for s in line.split(',') if s.strip()]
        if mode == 'INSTANCE':
            raise ValueError("Translated/rotated instances are not supported")
        if mode == 'NODE':
            if len(fields) != 4 or int(fields[0]) in nodes:
                raise ValueError(f"Invalid or duplicate node at {lineno}")
            nodes[int(fields[0])] = [float(v.replace('D', 'E').replace('d', 'e')) for v in fields[1:]]
        elif mode == 'ELEMENT':
            if len(fields) != 9 or int(fields[0]) in elements:
                raise ValueError(f"Invalid/duplicate eight-node connectivity at {lineno}")
            elements[int(fields[0])] = [int(v) for v in fields[1:]]
        elif mode == 'NSET':
            if not all(s.lstrip('-+').isdigit() for s in fields):
                raise ValueError("NSET references are not supported by this geometry reader")
            values = [int(s) for s in fields]
            if 'GENERATE' in flags:
                if len(values) != 3 or values[2] <= 0:
                    raise ValueError("Invalid generated NSET")
                values = list(range(values[0], values[1]+1, values[2]))
            sets.setdefault(options['NSET'], []).extend(values)
    if not nodes or not elements:
        raise ValueError("No Hex8 mesh found")
    labels = np.array(sorted(nodes), dtype=np.int64)
    elabels = np.array(sorted(elements), dtype=np.int64)
    mapping = {int(label): i for i, label in enumerate(labels)}
    cells = np.array([[mapping[n] for n in elements[e]] for e in elabels], dtype=np.int64)
    points = np.array([nodes[n] for n in labels], dtype=np.float64)
    nsets = {k: np.array(sorted({mapping[n] for n in v}), dtype=np.int64) for k, v in sets.items()}
    if not np.isfinite(points).all() or len(np.unique(cells)) != len(points):
        raise ValueError("Non-finite coordinates or disconnected/unused nodes")
    return Mesh(points, cells, labels, elabels, nsets, hashlib.sha256(data).hexdigest())


def structured_mesh(x, y, z):
    """Small verification mesh, not a substitute for the supplied reference mesh."""
    points = np.array([[a,b,c] for c in z for b in y for a in x], dtype=float)
    nx, ny = len(x), len(y)
    def node(i,j,k):
        return i + nx*(j + ny*k)
    cells = []
    for k in range(len(z)-1):
        for j in range(ny-1):
            for i in range(nx-1):
                cells.append([node(i,j,k), node(i+1,j,k), node(i+1,j+1,k), node(i,j+1,k),
                              node(i,j,k+1), node(i+1,j,k+1), node(i+1,j+1,k+1), node(i,j+1,k+1)])
    cells = np.array(cells, dtype=np.int64)
    digest = hashlib.sha256(points.tobytes()+cells.tobytes()).hexdigest()
    return Mesh(points, cells, np.arange(1,len(points)+1), np.arange(1,len(cells)+1), {}, digest)


def block_constraints(mesh, patch_bounds):
    """Return [node,component] constrained mask and patch-node mask."""
    p = mesh.points
    lo, hi = p.min(0), p.max(0)
    tol = 1e-10 * max(np.ptp(p, axis=0))
    bottom = np.isclose(p[:,2], lo[2], atol=tol, rtol=0)
    xsides = np.isclose(p[:,0], lo[0], atol=tol, rtol=0) | np.isclose(p[:,0], hi[0], atol=tol, rtol=0)
    ysides = np.isclose(p[:,1], lo[1], atol=tol, rtol=0) | np.isclose(p[:,1], hi[1], atol=tol, rtol=0)
    x0,x1,y0,y1,ztop = patch_bounds
    top = np.isclose(p[:,2], ztop, atol=tol, rtol=0)
    patch = top & (p[:,0]>=x0-tol) & (p[:,0]<=x1+tol) & (p[:,1]>=y0-tol) & (p[:,1]<=y1+tol)
    if not (lo[0]<x0<x1<hi[0] and lo[1]<y0<y1<hi[1] and abs(ztop-hi[2])<tol):
        raise ValueError("Patch must be strictly interior to the top face")
    if not patch.any() or np.any(patch & bottom):
        raise ValueError("Invalid patch nodes")
    for name, mask in [('BOTTOM', bottom), ('XSIDES', xsides & ~bottom),
                       ('YSIDES', ysides & ~bottom), ('PATCH', patch)]:
        if name in mesh.nsets and not np.array_equal(mesh.nsets[name], np.flatnonzero(mask)):
            raise ValueError(f"INP {name} node set differs from configured geometry BC")
    # Check the patch boundary follows element faces and has exactly the specified area.
    faces = mesh.cells[:,4:8]
    on_patch = patch[faces].all(1)
    q = p[faces[on_patch]]
    area = (np.linalg.norm(np.cross(q[:,1]-q[:,0], q[:,2]-q[:,0]), axis=1)
            + np.linalg.norm(np.cross(q[:,2]-q[:,0], q[:,3]-q[:,0]), axis=1)).sum()/2
    if not np.isclose(area, (x1-x0)*(y1-y0), rtol=1e-10):
        raise ValueError("Patch is not mesh-aligned or has the wrong area")
    mask = np.zeros_like(p, dtype=bool)
    mask[bottom,:] = True
    mask[xsides,0] = True
    mask[ysides,1] = True
    mask[patch,2] = True
    return mask, patch
