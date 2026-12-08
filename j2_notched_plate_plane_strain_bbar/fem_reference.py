"""Newton FEM reference for the one-element-thick plane-strain B-bar plate.

Coordinates and displacement are in m, stress in GPa, and forces in GN.
The prescribed values are total vertical displacements of the upper boundary.
"""
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from abaqus_mesh import setup_domain
from bbar_fem import GaussToNodalHex, Prep_B_physical_Hex
from displacement_network import TensorVonMisesStress


# Kelvin components [xx, yy, zz, sqrt(2) xy] preserve the tensor inner product.
_TRACE = np.array([1., 1., 1., 0.])
_VOLUME = np.outer(_TRACE, _TRACE)
_DEVIATOR = np.eye(4) - _VOLUME / 3.


def _plane_bbar(quad, node_pairs):
    """Combine coincident in-plane DOFs and form the modified strain operator."""
    gradient, _, _, mean_gradient_xy = (value.numpy() for value in quad[:4])
    ordered = np.sort(node_pairs, axis=1)
    node4 = ordered[:, ::2]
    if not np.array_equal(node4, ordered[:, 1::2]) or np.any(np.diff(node4,axis=1) == 0):
        raise ValueError("Expected one extruded Hex8 layer with four distinct in-plane nodes per element")
    bbar = np.zeros((*gradient.shape[:2], 4, 8))
    for j in range(4):
        pair = node_pairs == node4[:,j,None]
        g = np.einsum("ea,egai->egi", pair, gradient[..., :2])
        mean_g = np.einsum("ea,eai->ei", pair, mean_gradient_xy)
        correction = (mean_g[:, None, :] - g) / 2.
        bbar[:,:,0,2*j:2*j+2] = correction
        bbar[:,:,1,2*j:2*j+2] = correction
        bbar[:,:,0,2*j] += g[:,:,0]
        bbar[:,:,1,2*j+1] += g[:,:,1]
        bbar[:,:,3,2*j] = g[:,:,1] / np.sqrt(2.)
        bbar[:,:,3,2*j+1] = g[:,:,0] / np.sqrt(2.)
    dofs = (2 * node4[:,:,None] + np.arange(2)).reshape(-1,8)
    return bbar, dofs


def _as_tensor(kelvin):
    tensor = np.zeros((*kelvin.shape[:-1], 3, 3))
    tensor[...,0,0], tensor[...,1,1], tensor[...,2,2] = np.moveaxis(kelvin[...,:3], -1, 0)
    tensor[...,0,1] = tensor[...,1,0] = kelvin[...,3] / np.sqrt(2.)
    return tensor


def solve_reference(mesh_path, prescribed_displacements, *, young_modulus=200., poisson_ratio=.2,
                    yield_stress=.3, hardening_modulus=22.22222):
    """Return the physical fields at each converged step, starting from virgin J2 material.

    Pass the .inp file and the successive target displacements (e.g. [0.01, 0, -0.01]).
    Elastic trials in every Newton iteration use the last *converged* Gauss-point history.
    """
    domain = setup_domain(str(Path(mesh_path).with_suffix("")), [.5, .5, 1.])
    nodes, conn = domain["Nodes"].cpu(), domain["EleConn"].cpu()
    xyz = nodes.numpy()
    xy, layer_pairs = np.unique(xyz[:,:2], axis=0, return_inverse=True)
    if not np.all(np.bincount(layer_pairs) == 2):
        raise ValueError("The plane-strain reference requires one element through thickness")
    quad = Prep_B_physical_Hex(nodes, conn, len(conn))
    weights = (quad[1] * quad[2]).numpy()
    if weights.shape != (len(conn), 8) or np.any(weights <= 0):
        raise ValueError("The B-bar reference requires eight positive quadrature weights per Hex8.")
    bbar, dofs = _plane_bbar(quad, layer_pairs[conn.numpy()])
    row = np.broadcast_to(dofs[:,:,None], (len(conn),8,8)).ravel()
    col = np.broadcast_to(dofs[:,None,:], (len(conn),8,8)).ravel()
    ndof = 2 * len(xy)
    bottom = np.isclose(xy[:,1], xy[:,1].min(), rtol=0., atol=1.e-8)
    top = np.isclose(xy[:,1], xy[:,1].max(), rtol=0., atol=1.e-8)
    left = np.isclose(xy[:,0], xy[:,0].min(), rtol=0., atol=1.e-8)
    free = ~np.column_stack((left, top | bottom)).ravel()
    y_fraction = (xy[:,1] - xy[:,1].min()) / np.ptp(xy[:,1])

    mu = young_modulus / (2 * (1 + poisson_ratio))
    bulk = young_modulus / (3 * (1 - 2 * poisson_ratio))
    beta = 3 * mu / (3 * mu + hardening_modulus)
    ep = np.zeros((*weights.shape, 4))
    peeq = np.zeros_like(weights)
    u = np.zeros(ndof)

    def evaluate(candidate, tangent=False):
        strain = np.einsum("egai,ei->ega", bbar, candidate[dofs])
        elastic_trial = strain - ep
        trial = 2 * mu * (elastic_trial @ _DEVIATOR)
        q = np.sqrt(1.5) * np.linalg.norm(trial, axis=-1)
        strength = yield_stress + hardening_modulus * peeq
        active = q > strength
        dp = np.maximum(q - strength, 0.) / (3 * mu + hardening_modulus)
        dp_over_q = np.divide(dp, q, out=np.zeros_like(dp), where=active)
        scale = 1. - 3 * mu * dp_over_q
        stress = bulk * (elastic_trial @ _TRACE)[...,None] * _TRACE + scale[...,None] * trial
        f_element = np.einsum("egai,ega,eg->ei", bbar, stress, weights, optimize=True)
        force = np.bincount(dofs.ravel(), weights=f_element.ravel(), minlength=ndof)
        ep_new = ep + 1.5 * dp_over_q[...,None] * trial
        stiffness = None
        if tangent:
            modulus = bulk * _VOLUME + 2 * mu * scale[...,None,None] * _DEVIATOR
            s = trial[active]
            correction = 3 * mu * beta * strength[active] / q[active]**3
            modulus[active] -= correction[:,None,None] * (s[:,:,None] * s[:,None,:])
            ke = np.einsum("egai,egab,egbj,eg->eij", bbar, modulus, bbar, weights, optimize=True)
            stiffness = coo_matrix((ke.ravel(), (row,col)), shape=(ndof,ndof)).tocsr()
        return force, stress, ep_new, peeq + dp, stiffness

    results = []
    previous = 0.
    for step, target in enumerate(prescribed_displacements, start=1):
        u[1::2] += (target - previous) * y_fraction
        u.reshape(-1,2)[top,1] = target
        for iteration in range(80):
            force, stress, ep_trial, peeq_trial, stiffness = evaluate(u, tangent=True)
            norm = np.linalg.norm(force[free])
            if norm < 1.e-12:
                break
            correction = np.zeros_like(u)
            correction[free] = spsolve(stiffness[free][:,free], -force[free])
            length = 1.
            while np.linalg.norm(evaluate(u + length * correction)[0][free]) >= norm:
                length *= .5
                if length < 1.e-8:
                    raise RuntimeError(f"FEM line search failed at step {step}, iteration {iteration}")
            u += length * correction
        else:
            raise RuntimeError(f"FEM Newton iterations did not converge at step {step}")
        ep, peeq = ep_trial, peeq_trial
        previous = target
        full_u = np.zeros_like(xyz)
        full_u[:,:2] = u.reshape(-1,2)[layer_pairs]
        stress_gp = torch.from_numpy(_as_tensor(stress))
        stress_nodal = GaussToNodalHex(stress_gp, quad, conn, len(nodes))
        peeq_nodal = GaussToNodalHex(torch.from_numpy(peeq), quad, conn, len(nodes))
        results.append(dict(quadrature_rule="Hex8_plane_strain_Bbar_2x2x2", gauss_point_count=8,
                            displacement=full_u, stress_nodal=stress_nodal.numpy(), peeq_nodal=peeq_nodal.numpy(),
                            mises_nodal=TensorVonMisesStress(stress_nodal).numpy(), stress_gauss=stress_gp.numpy(),
                            peeq_gauss=peeq.copy(), free_residual_norm=norm,
                            reaction_top_y=force.reshape(-1,2)[top,1].sum(),
                            reaction_bottom_y=force.reshape(-1,2)[bottom,1].sum()))
    return results
