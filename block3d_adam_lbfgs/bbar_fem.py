"""Small-strain 3D Hex8 B-bar and dimensionless J2 plasticity.

Adapted from Zilong Zhang's 2026.08.28 finite element implementation in the Borja Case_Bbar
program. All three normal strains use the same 1/3 volumetric projection.
Eight independent material histories per element; no nodal history recovery.
"""
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch


@dataclass(frozen=True)
class Material:
    E: float
    nu: float
    yield_stress: float
    hardening: float = 0.0  # linear isotropic; target problem has H=0

    def __post_init__(self):
        if not (self.E > 0 and -1 < self.nu < .5 and self.yield_stress > 0
                and self.hardening >= 0):
            raise ValueError("Invalid isotropic J2 material parameters")


@dataclass
class State:
    eps_p: torch.Tensor
    peeq: torch.Tensor

    @classmethod
    def zeros(cls, n_elements, like):
        return cls(like.new_zeros((n_elements, 8, 3, 3)),
                   like.new_zeros((n_elements, 8)))

    def committed(self):
        return State(self.eps_p.detach().clone(), self.peeq.detach().clone())


@dataclass
class Quadrature:
    gradient: torch.Tensor       # [element, gauss, node, spatial component]
    weight: torch.Tensor         # det(J) times quadrature weight
    mean_gradient: torch.Tensor  # volume-weighted, ALL THREE components


def Prep_B_physical_Hex(points, conn, nE=None):
    if conn.ndim != 2 or conn.shape[1] != 8:
        raise ValueError("Eight-node hexahedra are required")
    if nE is not None and nE != len(conn):
        raise ValueError("Inconsistent element count")
    signs = points.new_tensor([[-1,-1,-1], [1,-1,-1], [1,1,-1], [-1,1,-1],
                               [-1,-1,1], [1,-1,1], [1,1,1], [-1,1,1]])
    g = signs / np.sqrt(3.)
    f = 1 + g[:, None, :] * signs[None, :, :]
    natural = torch.stack([signs[None, :, j] * f[..., (j+1)%3] *
                           f[..., (j+2)%3] / 8 for j in range(3)], dim=-1)
    jac = torch.einsum('eai,gaj->egij', points[conn], natural)
    det = torch.linalg.det(jac)
    if not torch.isfinite(det).all() or torch.any(det <= 0):
        raise ValueError("Non-positive or non-finite Hex8 Jacobian")
    gradient = torch.einsum('gaj,egjk->egak', natural, torch.linalg.inv(jac))
    mean = (gradient * det[..., None, None]).sum(1) / det.sum(1)[:, None, None]
    return Quadrature(gradient, det, mean)


def _evaluate_gauss_strain(u, conn, quad):
    ue = u[conn]
    grad_u = torch.einsum('eai,egaj->egij', ue, quad.gradient)
    strain = .5 * (grad_u + grad_u.transpose(-1, -2))
    mean_trace = torch.einsum('eai,eai->e', ue, quad.mean_gradient)
    trace = strain.diagonal(dim1=-2, dim2=-1).sum(-1)
    correction = (mean_trace[:, None] - trace) / 3.
    return strain + correction[..., None, None] * torch.eye(3, dtype=u.dtype, device=u.device)


def stressLE(strain, material):
    mu = material.E / (2 * (1 + material.nu))
    lam = material.E * material.nu / ((1+material.nu) * (1-2*material.nu))
    tr = strain.diagonal(dim1=-2, dim2=-1).sum(-1)
    eye = torch.eye(3, dtype=strain.dtype, device=strain.device)
    return 2 * mu * strain + lam * tr[..., None, None] * eye


def deviator(tensor):
    tr = tensor.diagonal(dim1=-2, dim2=-1).sum(-1)
    return tensor - tr[..., None, None] / 3 * torch.eye(3, dtype=tensor.dtype, device=tensor.device)


def TensorVonMisesStress(stress):
    # vector_norm has a well-defined zero subgradient, unlike sqrt(sum(s*s)).
    return np.sqrt(1.5) * torch.linalg.vector_norm(deviator(stress), dim=(-2, -1))


def RadialReturn(strain, old, material):
    """Backward-Euler radial return, from immutable last ACCEPTED step state.

    Works in either physical or consistent dimensionless variables. When Ebar=1:
    sigma_y_bar=sigma_y/(E*eps_ref), Hbar=H/E, peeq_bar=peeq/eps_ref.
    No plastic strain / PEEQ is accumulated during optimizer trial evaluations.
    """
    trial = stressLE(strain - old.eps_p, material)
    s = deviator(trial)
    q = np.sqrt(1.5) * torch.linalg.vector_norm(s, dim=(-2, -1))
    mu = material.E / (2 * (1 + material.nu))
    delta_peeq = torch.relu(q - material.yield_stress - material.hardening * old.peeq)
    delta_peeq = delta_peeq / (3 * mu + material.hardening)
    # Protect the division BEFORE masking; avoids NaN backprop at virgin GPs.
    safe_q = q.clamp_min(torch.finfo(q.dtype).eps * material.yield_stress)
    delta_ep = (1.5 * delta_peeq / safe_q)[..., None, None] * s
    new = State(old.eps_p + delta_ep, old.peeq + delta_peeq)
    stress = trial - 2 * mu * delta_ep
    return stress, new


def assemble_force_from_stress(stress, conn, quad, number_of_nodes):
    """Work-conjugate Bbar.T sigma, including the full 3D mean correction."""
    force_gp = torch.einsum('egaj,egij->egai', quad.gradient, stress)
    pressure = stress.diagonal(dim1=-2, dim2=-1).sum(-1) / 3.
    force_gp = force_gp + pressure[..., None, None] * (quad.mean_gradient[:, None] - quad.gradient)
    element_force = (force_gp * quad.weight[..., None, None]).sum(1)
    return torch.index_add(stress.new_zeros((number_of_nodes, 3)), 0,
                           conn.reshape(-1), element_force.reshape(-1, 3))


def FE_Internal_Force_Gauss(u, conn, quad, old, material):
    strain = _evaluate_gauss_strain(u, conn, quad)
    stress, new = RadialReturn(strain, old, material)
    force = assemble_force_from_stress(stress, conn, quad, len(u))
    return force, strain, stress, new


def GaussToElementAverage(values, quad):
    extra = (None,) * (values.ndim - 2)
    weight = quad.weight[(...,) + extra]
    return (values * weight).sum(1) / weight.sum(1)


def AssembleElasticStiffnessHex(number_of_nodes, conn, quad, young_modulus, poisson_ratio):
    """One fixed sparse elastic Bbar.T D Bbar matrix; no plastic tangent."""
    material = Material(young_modulus, poisson_ratio, 1.)
    grad = quad.gradient.detach().cpu().numpy()
    mean = quad.mean_gradient.detach().cpu().numpy()
    weights = quad.weight.detach().cpu().numpy()
    connectivity = conn.detach().cpu().numpy()
    mu = material.E / (2 * (1 + material.nu))
    lam = material.E * material.nu / ((1 + material.nu) * (1 - 2 * material.nu))
    D = np.diag([2*mu]*3 + [mu]*3)
    D[:3, :3] += lam
    ke = np.zeros((len(conn), 24, 24))
    for g in range(8):
        d = grad[:, g]
        b = np.zeros((len(conn), 6, 24))
        for j in range(3):
            b[:, j, j::3] = d[..., j]
        for row, (i, j) in enumerate(((0,1), (1,2), (0,2)), start=3):
            b[:, row, i::3] = d[..., j]
            b[:, row, j::3] = d[..., i]
        # Every normal row gets the SAME 1/3 correction in x, y AND z DOFs.
        correction = ((mean - d) / 3.).reshape(len(conn), 24)
        b[:, :3, :] += correction[:, None, :]
        ke += (b.transpose(0, 2, 1) @ D @ b) * weights[:, g, None, None]
    dofs = (3 * connectivity[..., None] + np.arange(3)).reshape(-1, 24)
    rows = np.broadcast_to(dofs[:, :, None], ke.shape).reshape(-1)
    cols = np.broadcast_to(dofs[:, None, :], ke.shape).reshape(-1)
    K = sp.coo_matrix((ke.reshape(-1), (rows, cols)), shape=(3*number_of_nodes,)*2).tocsr()
    K.sum_duplicates()
    K.eliminate_zeros()
    return K


class _ElasticInverseQuadratic(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, preconditioner):
        solution = preconditioner.solve(residual)
        ctx.save_for_backward(solution)
        return .5 * torch.dot(residual, solution)

    @staticmethod
    def backward(ctx, grad_output):
        solution, = ctx.saved_tensors
        return grad_output * solution, None


class ElasticStiffnessPreconditioner:
    """CPU sparse LU reused at every loss evaluation, including GPU training.

    Exact first derivative of 0.5 r_f.T K0_ff^-1 r_f; higher derivatives through
    this custom function are intentionally unsupported. Adam/L-BFGS need first
    derivatives only. One CPU/GPU transfer per loss is required on CUDA.
    """
    def __init__(self, stiffness, free_dof_mask):
        mask = free_dof_mask.detach().cpu().numpy().reshape(-1).astype(bool)
        if stiffness.shape != (mask.size, mask.size) or not mask.any():
            raise ValueError("Invalid free DOF mask")
        self.indices = np.flatnonzero(mask)
        K = stiffness[self.indices][:, self.indices].tocsc()
        skew = K - K.T
        self.symmetry_error = max(np.abs(skew.data), default=0.) / max(np.max(np.abs(K.data)), 1.)
        if self.symmetry_error > 1e-10 or not np.isfinite(K.data).all() or np.any(K.diagonal() <= 0):
            raise ValueError("Elastic Kff failed symmetry/finiteness/diagonal checks")
        self.matrix = ((K+K.T)*.5).tocsc()
        self.factor = spla.splu(self.matrix)
        self._checked = False

    def solve(self, residual):
        r = np.ascontiguousarray(residual.detach().cpu().numpy(), dtype=np.float64)
        if r.shape != (len(self.indices),) or not np.isfinite(r).all():
            raise ValueError("Invalid free residual")
        x = self.factor.solve(r)
        if not np.isfinite(x).all():
            raise FloatingPointError("Non-finite elastic solve")
        if not self._checked and np.linalg.norm(r) > 0:
            err = np.linalg.norm(self.matrix @ x-r) / np.linalg.norm(r)
            if err > 1e-8:
                raise ValueError(f"Elastic solve relative error {err}")
            self._checked = True
        return torch.as_tensor(x, dtype=residual.dtype, device=residual.device)

    def quadratic_loss(self, residual):
        return _ElasticInverseQuadratic.apply(residual, self)
