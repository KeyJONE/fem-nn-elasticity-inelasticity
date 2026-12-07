"""Small-strain 3D Hex8 reference solution for an octant of a cube with a spherical cavity."""

from itertools import product

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


# Reference-node order: counterclockwise around the inner and then the outer face.
HEX_SIGNS = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                      [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]])


def octant_mesh(a, radius, n_tangent, n_radial, radial_growth=1.0):
    """Join the x-, y- and z-face blocks along their common rays using shared node IDs."""
    if not 0 < radius < a or n_tangent < 1 or n_radial < 1:
        raise ValueError("Require 0 < radius < a and positive mesh subdivisions.")
    if not np.isfinite(radial_growth) or radial_growth < 1:
        raise ValueError("Require a finite outward layer growth factor of at least one.")
    # Distances measured along each ray, in units of its mean layer thickness.
    layers = np.r_[0., np.cumsum(radial_growth ** np.arange(n_radial, dtype=float))]
    layers *= n_radial / layers[-1]
    layers[-1] = n_radial
    node_ids = {}
    xyz = []
    cells = []
    for face in range(3):
        block = np.empty((n_tangent + 1, n_tangent + 1, n_radial + 1), dtype=int)
        for i, j, k in np.ndindex(block.shape):
            ray = np.empty(3, dtype=int)
            ray[face] = n_tangent
            ray[(face + 1) % 3] = i
            ray[(face + 2) % 3] = j
            key = (*ray, k)
            if key not in node_ids:
                inner = radius * ray / np.linalg.norm(ray)
                outer = a * ray / n_tangent
                level = layers[k]
                point = ((n_radial - level) * inner + level * outer) / n_radial
                node_ids[key] = len(xyz)
                xyz.append(point)
            block[i, j, k] = node_ids[key]
        offsets = (HEX_SIGNS + 1) // 2
        for index in np.ndindex(n_tangent, n_tangent, n_radial):
            cells.append(block[tuple((offsets + index).T)])
    return np.asarray(xyz), np.asarray(cells)


def assemble_stiffness(xy, elements, young, poisson):
    """Use eight Gauss points, engineering shear strains and isotropic 3D elasticity."""
    shear = young / (2 * (1 + poisson))
    lame = young * poisson / ((1 + poisson) * (1 - 2 * poisson))
    material = np.diag([2 * shear] * 3 + [shear] * 3)
    material[:3, :3] += lame
    coords = xy[elements]
    stiffness = np.zeros((len(elements), 24, 24))
    min_det = np.inf
    volume = 0.0
    for gauss in product([-1 / np.sqrt(3), 1 / np.sqrt(3)], repeat=3):
        factors = 1 + HEX_SIGNS * gauss
        deriv = HEX_SIGNS * np.roll(factors, 1, axis=1) * np.roll(factors, 2, axis=1) / 8
        jac = coords.transpose(0, 2, 1) @ deriv
        det = np.linalg.det(jac)
        if np.any(det <= 0):
            raise ValueError("Nonpositive Hex8 Jacobian at a Gauss point.")
        min_det = min(min_det, det.min())
        volume += det.sum()
        grad = deriv @ np.linalg.inv(jac)
        dx, dy, dz = grad.transpose(2, 0, 1)
        b = np.zeros((len(elements), 6, 24))
        b[:, 0, 0::3], b[:, 1, 1::3], b[:, 2, 2::3] = dx, dy, dz
        b[:, 3, 0::3], b[:, 3, 1::3] = dy, dx
        b[:, 4, 1::3], b[:, 4, 2::3] = dz, dy
        b[:, 5, 0::3], b[:, 5, 2::3] = dz, dx
        stiffness += (b.transpose(0, 2, 1) @ material @ b) * det[:, None, None]
    dofs = (3 * elements[:, :, None] + np.arange(3)).reshape(-1, 24)
    rows = np.repeat(dofs, 24, axis=1)
    cols = np.tile(dofs, (1, 24))
    n = xy.size
    matrix = coo_matrix((stiffness.ravel(), (rows.ravel(), cols.ravel())), shape=(n, n)).tocsr()
    matrix.eliminate_zeros()
    return matrix, float(min_det), float(volume)


def build_model(a=1.0, R=0.3, E=100e6, nu=0.3, P_true=100e3, n_tangent=7, n_radial=12,
                radial_growth=1.14):
    """Assemble the octant system in SI units and solve it once to synthesize observations."""
    if E <= 0 or not -1 < nu < 0.5 or P_true <= 0:
        raise ValueError("Require E > 0, -1 < nu < 0.5 and positive tensile traction.")
    xy, elements = octant_mesh(a, R, n_tangent, n_radial, radial_growth)
    matrix, min_det, mesh_volume = assemble_stiffness(xy, elements, E, nu)
    fixed = (xy == 0).ravel()   # x=0: u=0, y=0: v=0, z=0: w=0
    free = np.flatnonzero(~fixed)
    outer_faces = elements[:, 4:]
    top_faces = outer_faces[np.all(np.isclose(xy[outer_faces, 2], a, rtol=1e-13, atol=0), axis=1)]
    assert len(top_faces) == n_tangent**2
    # Outer faces at z=a are equal squares. A constant +z traction gives A/4 per face node.
    f_unit = np.zeros(xy.size)
    np.add.at(f_unit, 3 * top_faces.ravel() + 2, (a / n_tangent)**2 / 4)
    np.testing.assert_allclose(f_unit.reshape(-1, 3).sum(axis=0), [0, 0, a**2], rtol=1e-13)
    cavity_nodes = np.isclose(np.linalg.norm(xy, axis=1), R, rtol=1e-12, atol=0)
    assert cavity_nodes.sum() == (n_tangent + 1)**3 - n_tangent**3
    u = np.zeros(xy.size)
    u[free] = spsolve(matrix[free][:, free], (P_true * f_unit)[free])
    residual = matrix @ u - P_true * f_unit
    free_rel = np.linalg.norm(residual[free]) / np.linalg.norm((P_true * f_unit)[free])
    if not np.isfinite(free_rel) or free_rel > 1e-9:
        raise RuntimeError(f"Excessive free-DOF relative residual {free_rel:g}.")
    reactions = np.where(fixed, residual, 0).reshape(-1, 3).sum(axis=0)
    np.testing.assert_allclose(reactions, [0, 0, -P_true * a**2], atol=1e-9 * P_true * a**2)
    return dict(xy=xy, elements=elements, K=matrix, f_unit=f_unit, free=free, U_true=u.reshape(-1, 3),
                a=a, R=R, E=E, nu=nu, P_true=P_true, min_detJ=min_det, mesh_volume=mesh_volume,
                reaction_xyz=reactions, free_relative_residual=float(free_rel))
