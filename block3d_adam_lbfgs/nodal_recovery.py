"""Read-only nodal recovery for matched full-block NN and ABAQUS snapshots.

Recover six stress components and PEEQ on the full mesh, volume-average at
shared nodes, then compute Mises. Only the display geometry is quartered.
Volume weighting belongs to this recovery; the reported relative L2 errors
use ordinary, unweighted norms of all full-mesh nodal values.
"""
from pathlib import Path
import hashlib
import re
import warnings

import numpy as np

FIELD_NAMES = ('Ux', 'Uy', 'Uz', 'Mises', 'PEEQ')
FIELD_UNITS = ('m', 'm', 'm', 'kPa', 'dimensionless')
STRESS_NAMES = ('S11', 'S22', 'S33', 'S12', 'S13', 'S23')
NODE_SIGNS = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                      [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], dtype=float)
NN_GP_NATURAL = NODE_SIGNS / np.sqrt(3.)
# Actual Abaqus integrationPoint numbers, verified against the source ODB.
ABAQUS_GP_NATURAL = NN_GP_NATURAL[[0,1,3,2,4,5,7,6]]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_npz(path):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Reading .*required additional header parsing.*')
        with np.load(path, allow_pickle=False) as source:
            return {key: source[key].copy() for key in source.files}


def interpolation_matrix(natural):
    natural = np.asarray(natural, dtype=float)
    if natural.shape != (8,3) or not np.isfinite(natural).all():
        raise ValueError('Exactly eight finite GP natural coordinates required')
    # This postprocessor supports the full 2x2x2 integration rule only.
    matches = np.all(np.isclose(natural[:,None,:], NN_GP_NATURAL[None,:,:],
                               rtol=0, atol=1e-12), axis=2)
    if not np.all(matches.sum(0)==1) or not np.all(matches.sum(1)==1):
        raise ValueError('Expected each of the eight Hex8 Gauss positions once')
    return np.prod(1+natural[:,None,:]*NODE_SIGNS[None,:,:], axis=2)/8


def element_volumes(points, cells):
    xyz = np.asarray(points)[np.asarray(cells)]
    volume = np.zeros(len(cells), dtype=float)
    for natural in NN_GP_NATURAL:
        derivative = np.empty((8,3))
        for axis in range(3):
            other = [j for j in range(3) if j != axis]
            derivative[:,axis] = NODE_SIGNS[:,axis]*np.prod(
                1+NODE_SIGNS[:,other]*natural[other], axis=1)/8
        determinant = np.linalg.det(np.einsum('eai,aj->eij', xyz, derivative))
        if not np.isfinite(determinant).all() or np.any(determinant <= 0):
            raise ValueError('Nonpositive or nonfinite Hex8 Jacobian')
        volume += determinant
    return volume


def recover_to_nodes(values, points, cells, natural=NN_GP_NATURAL, volume=None):
    """Extrapolate then average using initial element volumes on the FULL mesh."""
    values = np.asarray(values, dtype=float)
    if values.shape[:2] != (len(cells),8) or not np.isfinite(values).all():
        raise ValueError('Expected finite original eight-GP values per element')
    tail = values.shape[2:]
    flat = values.reshape(len(cells),8,-1)
    extrapolator = np.linalg.inv(interpolation_matrix(natural))
    local = np.einsum('ag,egc->eac', extrapolator, flat, optimize=True)
    volume = element_volumes(points,cells) if volume is None else np.asarray(volume)
    if volume.shape != (len(cells),) or not np.isfinite(volume).all() or np.any(volume<=0):
        raise ValueError('One positive initial volume per element is required')
    rows = np.asarray(cells).reshape(-1)
    attached = np.bincount(rows, weights=np.repeat(volume,8), minlength=len(points))
    if np.any(attached<=0):
        raise ValueError('Every node must have an attached element')
    nodal = np.zeros((len(points),flat.shape[-1]), dtype=float)
    np.add.at(nodal, rows, (local*volume[:,None,None]).reshape(-1,flat.shape[-1]))
    nodal /= attached[:,None]
    return nodal.reshape((len(points),)+tail), attached


def mises_from_stress(stress):
    """Von Mises of the recovered/averaged six-component nodal tensor."""
    s = np.asarray(stress)
    return np.sqrt(.5*((s[...,0]-s[...,1])**2+(s[...,1]-s[...,2])**2+
                       (s[...,2]-s[...,0])**2)+3*np.sum(s[...,3:]**2,axis=-1))


def _text(value):
    return value.decode('ascii') if isinstance(value, bytes) else str(value)


def _indices(labels, requested):
    labels, requested = np.asarray(labels), np.asarray(requested)
    if labels.ndim!=1 or requested.ndim!=1 or len(labels)!=len(requested):
        raise ValueError('Snapshot/reference label counts differ')
    if len(np.unique(labels))!=len(labels) or len(np.unique(requested))!=len(requested):
        raise ValueError('Duplicate node or element labels')
    order = np.argsort(labels)
    position = np.searchsorted(labels[order],requested)
    if np.any(position>=len(labels)) or not np.array_equal(labels[order][position],requested):
        raise ValueError('Snapshot/reference node or element label sets differ')
    return order[position]


def _stress_components(source, count, name):
    stress = np.asarray(source['stress_GP_kPa'], dtype=float)
    if stress.shape==(count,8,3,3):
        np.testing.assert_allclose(stress,stress.swapaxes(-1,-2),rtol=0,atol=1e-8,
                                   err_msg=name+' stress tensor is not symmetric')
        stress = np.stack([stress[...,i,j] for i,j in
                           ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))],axis=-1)
    elif stress.shape==(count,8,6):
        components = tuple('S'+_text(x).removeprefix('S') for x in source['stress_component_labels'])
        if len(set(components))!=6 or set(components)!=set(STRESS_NAMES):
            raise ValueError(name+' requires the six global 3D stress components')
        stress = stress[:,:,[components.index(c) for c in STRESS_NAMES]]
    else:
        raise ValueError(name+' stress must be eight GP tensors or six-component stresses')
    if not np.isfinite(stress).all():
        raise ValueError(name+' stress is not finite')
    return stress


def _step_number(nn, ref, snapshot_path, reference_path):
    candidates=[]
    if 'step' in nn:
        candidates.append(int(np.asarray(nn['step'])))
    for text, pattern in ((_text(ref.get('step_name','')),r'SETTLEMENT_(\d+)'),
                          (snapshot_path.parent.name,r'step_(\d+)'),
                          (reference_path.stem,r'abaqus_step_(\d+)')):
        match = re.fullmatch(pattern,text,re.IGNORECASE)
        if match:
            candidates.append(int(match.group(1)))
    if len(set(candidates))>1:
        raise ValueError('Snapshot and reference loading step numbers differ')
    return candidates[0] if candidates else None


def _quarter(points,cells,volume):
    lo,hi = points.min(0),points.max(0)
    if np.any(hi<=lo):
        raise ValueError('Expected a three-dimensional solid block')
    mid = .5*(lo+hi)
    tolerance = 1e-10*float(np.max(hi-lo))
    vertices = points[cells]
    crossing = ((vertices[:,:,:2].min(1)<mid[:2]-tolerance) &
                (vertices[:,:,:2].max(1)>mid[:2]+tolerance))
    if np.any(crossing):
        raise ValueError('The mesh must align with both x/y center cut planes')
    selected = np.flatnonzero(np.all(vertices[:,:,:2]<=mid[:2]+tolerance,axis=(1,2)))
    if not len(selected):
        raise ValueError('The lower-x/lower-y quarter contains no elements')
    nodes = np.unique(cells[selected])
    np.testing.assert_allclose(points[nodes].min(0),lo,rtol=0,atol=tolerance)
    np.testing.assert_allclose(points[nodes].max(0),[mid[0],mid[1],hi[2]],rtol=0,atol=tolerance)
    np.testing.assert_allclose(volume[selected].sum(),.25*volume.sum(),rtol=1e-8,atol=1e-12,
                               err_msg='Expected a complete quarter of a solid block')
    return selected,nodes,np.searchsorted(nodes,cells[selected]),[[float(lo[0]),float(mid[0])],
        [float(lo[1]),float(mid[1])],[float(lo[2]),float(hi[2])]]


def recover_snapshot(snapshot_path, reference_path):
    """Return full nodal fields and quarter topology without writing any files.

    ``fields_*`` and ``errors_raw`` have N x 5 entries ordered as FIELD_NAMES.
    ``quarter_cells_indices``/``quarter_nodes_indices`` index the FULL arrays;
    ``quarter_cells`` indexes ``quarter_points``. Supports any saved load step.
    """
    snapshot_path,reference_path = Path(snapshot_path).resolve(),Path(reference_path).resolve()
    hashes = {str(path):sha256(path) for path in (snapshot_path,reference_path)}
    nn,ref = load_npz(snapshot_path),load_npz(reference_path)
    points = np.asarray(nn['coordinates_m'],dtype=float)
    cells = np.asarray(nn['connectivity'],dtype=np.int64)
    node_labels = np.asarray(nn['node_labels'],dtype=np.int64)
    element_labels = np.asarray(nn['element_labels'],dtype=np.int64)
    if (points.shape!=(len(node_labels),3) or cells.shape!=(len(element_labels),8)
            or not len(points) or not len(cells) or not np.isfinite(points).all()
            or np.any(cells<0) or np.any(cells>=len(points))):
        raise ValueError('Expected finite 3D coordinates and valid zero-based Hex8 connectivity')
    nr,er = _indices(ref['node_labels'],node_labels),_indices(ref['element_labels'],element_labels)
    np.testing.assert_allclose(ref['coordinates_m'][nr],points,rtol=0,atol=5e-7,
                               err_msg='Snapshot/reference coordinates differ')
    np.testing.assert_array_equal(ref['connectivity_node_labels'][er],node_labels[cells])
    if 'connectivity_node_labels' in nn:
        np.testing.assert_array_equal(nn['connectivity_node_labels'],node_labels[cells])
    stress_nn = _stress_components(nn,len(cells),'NN')
    stress_ref = _stress_components(ref,len(cells),'ABAQUS')[er]
    gp_numbers = np.asarray(ref.get('integration_point_numbers',np.arange(1,9)))
    if gp_numbers.shape!=(8,) or not np.array_equal(np.sort(gp_numbers),np.arange(1,9)):
        raise ValueError('ABAQUS GP axis must declare integrationPoint 1..8 exactly once')
    natural_ref = ABAQUS_GP_NATURAL[gp_numbers.astype(int)-1]
    declared_ref = ref.get('integration_point_natural_coordinates')
    legacy_override = False
    if declared_ref is not None:
        declared_ref = np.asarray(declared_ref,dtype=float)
        if declared_ref.shape!=(8,3):
            raise ValueError('Invalid ABAQUS GP coordinate metadata shape')
        if not np.allclose(declared_ref,natural_ref,rtol=0,atol=1e-12):
            if np.array_equal(gp_numbers,np.arange(1,9)) and np.allclose(
                    declared_ref,NN_GP_NATURAL,rtol=0,atol=1e-12):
                warnings.warn('Legacy ABAQUS perimeter-coordinate metadata is incorrect; '
                              'using verified integrationPoint 1..8 coordinates.',UserWarning)
                legacy_override = True
            else:
                raise ValueError('ABAQUS GP coordinates conflict with integrationPoint numbering')
    natural_nn = np.asarray(nn.get('integration_point_natural_coordinates',NN_GP_NATURAL),dtype=float)
    interpolation_matrix(natural_nn)
    peeq_nn,peeq_ref = np.asarray(nn['PEEQ_GP'],dtype=float),np.asarray(ref['PEEQ_GP'],dtype=float)[er]
    for name,peeq in (('NN',peeq_nn),('ABAQUS',peeq_ref)):
        if peeq.shape!=(len(cells),8) or not np.isfinite(peeq).all() or np.any(peeq<-1e-14):
            raise ValueError(name+' requires nonnegative finite integration-point PEEQ')
    volume = element_volumes(points,cells)
    recovered_ref,attached = recover_to_nodes(np.concatenate([stress_ref,peeq_ref[:,:,None]],axis=-1),
                                              points,cells,natural_ref,volume)
    recovered_nn,_ = recover_to_nodes(np.concatenate([stress_nn,peeq_nn[:,:,None]],axis=-1),
                                       points,cells,natural_nn,volume)
    u_nn,u_ref = np.asarray(nn['displacement_m'],dtype=float),np.asarray(ref['displacement_m'],dtype=float)[nr]
    if u_nn.shape!=points.shape or u_ref.shape!=points.shape or not np.isfinite(u_nn).all() or not np.isfinite(u_ref).all():
        raise ValueError('Displacements must be finite N x 3 arrays in meters')
    settlement = float(np.asarray(ref['settlement_m']))
    patch = np.isin(node_labels,ref['patch_node_labels'])
    if not patch.any() or patch.sum()!=len(ref['patch_node_labels']):
        raise ValueError('Reference loading patch labels do not match the full mesh')
    np.testing.assert_allclose(u_ref[patch,2],-settlement,rtol=1e-6,atol=1e-10)
    np.testing.assert_allclose(u_nn[patch,2],-settlement,rtol=1e-6,atol=1e-10,
                               err_msg='Snapshot/reference prescribed settlements differ')
    fields_ref = np.column_stack([u_ref,mises_from_stress(recovered_ref[:,:6]),recovered_ref[:,6]])
    fields_nn = np.column_stack([u_nn,mises_from_stress(recovered_nn[:,:6]),recovered_nn[:,6]])
    display_ref,display_nn = fields_ref.copy(),fields_nn.copy()
    display_ref[:,3:] = np.maximum(display_ref[:,3:],0.)
    display_nn[:,3:] = np.maximum(display_nn[:,3:],0.)
    errors = np.abs(fields_nn-fields_ref)
    qi,ni,qcells,bounds = _quarter(points,cells,volume)
    metadata = dict(step=_step_number(nn,ref,snapshot_path,reference_path),settlement_mm=1000*settlement,
        nn_source=str(snapshot_path),abaqus_source=str(reference_path),source_sha256=hashes,
        full_nodes=len(points),full_elements=len(cells),quarter_nodes=len(ni),quarter_elements=len(qi),
        quarter_bounds_m=bounds,field_names=list(FIELD_NAMES),field_units=list(FIELD_UNITS),
        full_volume_m3=float(volume.sum()),quarter_volume_m3=float(volume[qi].sum()),
        recovery='Full-domain 8GP extrapolation and initial-element-volume nodal average; then quarter selection.',
        mises_order='Average recovered six stress components, then compute nodal von Mises.',
        relative_L2='Unweighted norm(NN_raw-FEM_raw)/norm(FEM_raw), all full-model nodes, separately per field.',
        negative_rule='Display copies clip Mises/PEEQ to zero; absolute errors and L2 use raw fields.',
        abaqus_gp_natural_coordinates=natural_ref.tolist(),nn_gp_natural_coordinates=natural_nn.tolist(),
        incorrect_source_gp_metadata_overridden=legacy_override)
    for path,expected in hashes.items():
        if sha256(path)!=expected:
            raise RuntimeError('A source changed during postprocessing: '+path)
    return dict(points=points,cells=cells,node_labels=node_labels,element_labels=element_labels,
        u_nn=u_nn,u_abaqus=u_ref,fields_abaqus_raw=fields_ref,fields_nn_raw=fields_nn,
        fields_abaqus_display=display_ref,fields_nn_display=display_nn,errors_raw=errors,
        stress_abaqus_nodal_kPa=recovered_ref[:,:6],stress_nn_nodal_kPa=recovered_nn[:,:6],
        element_volumes=volume,attached_element_volumes=attached,
        quarter_cells_indices=qi,quarter_nodes_indices=ni,quarter_points=points[ni],
        quarter_cells=qcells,metadata=metadata)
