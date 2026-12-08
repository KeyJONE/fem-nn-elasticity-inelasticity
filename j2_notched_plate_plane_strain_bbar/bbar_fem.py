"""
@author: Zilong Zhang
2026.08.28
FEM implementation
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
from displacement_network import stressLE, decomposition, MisesStress


# Provide the material state used by the migrated FEM routines
def ConfigureFEMMaterial(kinematic, flow_stress, hardening_modulus, num_newton_itr, young_modulus, poisson_ratio,
                         yield_stress, identity_tensor):

    global KINEMATIC, FlowStress, HardeningModulus, Num_Newton_itr
    global YM, PR, sig_y0, identity
    KINEMATIC = kinematic
    FlowStress = flow_stress
    HardeningModulus = hardening_modulus
    Num_Newton_itr = num_newton_itr
    YM = young_modulus
    PR = poisson_ratio
    sig_y0 = yield_stress
    identity = identity_tensor


# B strain-displacement matrix
def Prep_B_physical_Hex(P, conn, nE):
    """Prepare C3D8 eight-point integration with a plane B-bar cache.
    Returns gradients, determinants, weights, mean xy gradients, and the
    Gauss-to-node extrapolation matrix used only for nodal postprocessing.
    """
    if conn.shape[1] != 8:
        raise ValueError('Prep_B_physical_Hex requires 8-node hexahedra')
    if conn.shape[0] != nE:
        raise ValueError('nE does not match the hexahedral connectivity')

    gauss_abscissa = 1.0 / np.sqrt(3.0)
    gauss_points = P.new_tensor([
        [-gauss_abscissa, -gauss_abscissa, -gauss_abscissa],
        [ gauss_abscissa, -gauss_abscissa, -gauss_abscissa],
        [ gauss_abscissa,  gauss_abscissa, -gauss_abscissa],
        [-gauss_abscissa,  gauss_abscissa, -gauss_abscissa],
        [-gauss_abscissa, -gauss_abscissa,  gauss_abscissa],
        [ gauss_abscissa, -gauss_abscissa,  gauss_abscissa],
        [ gauss_abscissa,  gauss_abscissa,  gauss_abscissa],
        [-gauss_abscissa,  gauss_abscissa,  gauss_abscissa],])

    node_signs = P.new_tensor([
        [-1.0, -1.0, -1.0],
        [ 1.0, -1.0, -1.0],
        [ 1.0,  1.0, -1.0],
        [-1.0,  1.0, -1.0],
        [-1.0, -1.0,  1.0],
        [ 1.0, -1.0,  1.0],
        [ 1.0,  1.0,  1.0],
        [-1.0,  1.0,  1.0],])

    xi = gauss_points[:, 0:1]
    eta = gauss_points[:, 1:2]
    zeta = gauss_points[:, 2:3]
    sx = node_signs[:, 0].unsqueeze(0)
    sy = node_signs[:, 1].unsqueeze(0)
    sz = node_signs[:, 2].unsqueeze(0)
    dN_dnatural = torch.stack((
        0.125 * sx * (1.0 + sy * eta) * (1.0 + sz * zeta),
        0.125 * sy * (1.0 + sx * xi) * (1.0 + sz * zeta),
        0.125 * sz * (1.0 + sx * xi) * (1.0 + sy * eta)), dim=-1)

    element_nodes = P[conn]
    jacobian = torch.einsum('eai,gaj->egij', element_nodes, dN_dnatural)
    detJ = torch.linalg.det(jacobian)
    if torch.any(detJ <= 0.0):
        raise ValueError('C3D8 full integration found a non-positive Jacobian determinant')
    jacobian_inverse = torch.linalg.inv(jacobian)
    B_physical = torch.einsum('gaj,egjk->egak', dN_dnatural, jacobian_inverse)
    gauss_weights = torch.ones(gauss_points.shape[0], dtype=P.dtype, device=P.device)
    # Same in-plane 1/2 B-bar projection as the Bbar solver.
    integration_weights = detJ * gauss_weights.unsqueeze(0)
    mean_gradient_xy = torch.sum(B_physical[..., :2] * integration_weights[:, :, None, None], dim=1)\
                       / torch.sum(integration_weights, dim=1)[:, None, None]
    # Ordinary Hex8 interpolation, independent of the plane B-bar operator.
    node_to_gauss = 0.125 * (1.0 + sx * xi) * (1.0 + sy * eta) * (1.0 + sz * zeta)
    gauss_to_node = torch.linalg.solve(
        node_to_gauss, torch.eye(8, dtype=P.dtype, device=P.device))
    return [B_physical, detJ, gauss_weights, mean_gradient_xy, gauss_to_node]


def unpack_quadrature(Ele_info, conn):
    """Return element data with an explicit integration-point dimension."""
    if len(Ele_info) >= 3:
        return Ele_info[:3]
    B_physical, detJ = Ele_info
    if B_physical.dim() == 3:
        B_physical = B_physical.unsqueeze(1)
        detJ = detJ.unsqueeze(1)
    legacy_weight = 8.0 if conn.shape[1] == 8 else 1.0
    weights = detJ.new_tensor([legacy_weight])
    return B_physical, detJ, weights


def GaussToElementAverage(values, Ele_info):
    """Volume-average a tensor/scalar field over each element's Gauss points."""
    _, detJ, gauss_weights = Ele_info[:3]
    integration_weights = detJ * gauss_weights.unsqueeze(0)
    extra_dimensions = values.dim() - integration_weights.dim()
    expanded_weights = integration_weights.reshape(integration_weights.shape + (1,) * extra_dimensions)
    numerator = torch.sum(values * expanded_weights, dim=1)
    denominator = torch.sum(integration_weights, dim=1).reshape((integration_weights.shape[0],) + (1,) * extra_dimensions)
    return numerator / denominator


@torch.no_grad()
def GaussToNodalHex(values, Ele_info, conn, number_of_nodes):
    """Extrapolate eight-GP fields, then volume-average shared-node values.

    Accepts '[nE, 8, ...]' tensors or scalars. Recovery is for output only:
    the independent Gauss-point material histories are never modified.
    """
    if values.shape[:2] != (conn.shape[0], 8) or conn.shape[1] != 8:
        raise ValueError("C3D8 nodal recovery requires eight Gauss points and nodes")
    _, detJ, gauss_weights = Ele_info[:3]
    element_volume = torch.sum(detJ * gauss_weights.unsqueeze(0), dim=1)
    gauss_to_node = Ele_info[4]
    flat_values = values.reshape(conn.shape[0], 8, -1)
    element_values = torch.einsum('ag,egk->eak', gauss_to_node, flat_values)

    # Each attached element contributes its extrapolated value times its
    # whole volume, matching recover_nodal_var_Q4's area weights when t is
    # constant. Coordinate normalization cancels between numerator/denominator.
    node_ids = conn.reshape(-1)
    weighted_values = element_values * element_volume[:, None, None]
    nodal_values = torch.index_add(
        values.new_zeros((number_of_nodes, flat_values.shape[-1])), 0,
        node_ids, weighted_values.reshape(-1, flat_values.shape[-1]))
    nodal_volume = torch.index_add(
        values.new_zeros(number_of_nodes), 0, node_ids,
        element_volume[:, None].expand(-1, 8).reshape(-1))
    if torch.any(nodal_volume <= 0.0):
        raise ValueError("Nodal recovery requires positive attached volume at every node")
    return (nodal_values / nodal_volume[:, None]).reshape(
        (number_of_nodes,) + values.shape[2:])


def AssembleElasticStiffnessHex(number_of_nodes, conn, Ele_info, young_modulus, poisson_ratio, force_assembly_scale=1.0):
    """Assemble the fixed C3D8 elastic stiffness used as a preconditioner.
    The inputs must use the same coordinate and force system as the active
    residual assembly.  In the dimensionless solver this means coordinates
    normalized by ''L_ref'', ''young_modulus=1'' and the same
    ''force_assembly_scale'' passed to :func:''FE_Internal_Force_Gauss''.
    The returned sparse matrix uses the global ordering
    ''[u0x, u0y, u0z, u1x, ...]''. A three-dimensional isotropic tangent is
    retained; plane strain is imposed later by removing all constrained DOFs.
    """
    if conn.shape[1] != 8:
        raise ValueError("Elastic preconditioning currently requires C3D8 elements")
    if number_of_nodes <= 0:
        raise ValueError("number_of_nodes must be positive")
    if young_modulus <= 0.0:
        raise ValueError("Elastic preconditioner requires E > 0")
    if not (-1.0 < poisson_ratio < 0.5):
        raise ValueError("Elastic preconditioner requires -1 < poisson_ratio < 0.5")
    if force_assembly_scale <= 0.0:
        raise ValueError("force_assembly_scale must be positive")

    gradients, detJ, gauss_weights = unpack_quadrature(Ele_info, conn)
    mean_gradient_xy = np.asarray(Ele_info[3].detach().cpu().numpy(), dtype=np.float64)
    gradients = np.asarray(gradients.detach().cpu().numpy(), dtype=np.float64)
    determinant = np.asarray(detJ.detach().cpu().numpy(), dtype=np.float64)
    weights = np.asarray(gauss_weights.detach().cpu().numpy(), dtype=np.float64)
    connectivity = conn.detach().cpu().numpy().astype(np.int64, copy=False)

    number_of_elements = connectivity.shape[0]
    if gradients.shape != (number_of_elements, weights.size, 8, 3):
        raise ValueError("Unexpected C3D8 gradient dimensions while assembling K0")
    if determinant.shape != (number_of_elements, weights.size):
        raise ValueError("Unexpected Jacobian dimensions while assembling K0")
    if (not np.all(np.isfinite(gradients))
            or not np.all(np.isfinite(determinant))
            or not np.all(np.isfinite(weights))):
        raise ValueError("Non-finite quadrature data found while assembling K0")
    if np.any(determinant <= 0.0) or np.any(weights <= 0.0):
        raise ValueError("Elastic preconditioner requires positive Jacobians and weights")

    lame_lambda = (young_modulus * poisson_ratio / ((1.0 + poisson_ratio) * (1.0 - 2.0 * poisson_ratio)))
    shear_modulus = young_modulus / (2.0 * (1.0 + poisson_ratio))
    elasticity = np.zeros((6, 6), dtype=gradients.dtype)
    elasticity[:3, :3] = lame_lambda
    elasticity[0, 0] += 2.0 * shear_modulus
    elasticity[1, 1] += 2.0 * shear_modulus
    elasticity[2, 2] += 2.0 * shear_modulus
    # Engineering shear strains [gamma_xy, gamma_yz, gamma_xz] are used.
    elasticity[3, 3] = shear_modulus
    elasticity[4, 4] = shear_modulus
    elasticity[5, 5] = shear_modulus

    element_stiffness = np.zeros((number_of_elements, 24, 24), dtype=gradients.dtype)
    for gauss_index in range(weights.size):
        gradient = gradients[:, gauss_index]
        strain_displacement = np.zeros((number_of_elements, 6, 24), dtype=gradients.dtype)
        strain_displacement[:, 0, 0::3] = gradient[:, :, 0]
        strain_displacement[:, 1, 1::3] = gradient[:, :, 1]
        strain_displacement[:, 2, 2::3] = gradient[:, :, 2]
        strain_displacement[:, 3, 0::3] = gradient[:, :, 1]
        strain_displacement[:, 3, 1::3] = gradient[:, :, 0]
        strain_displacement[:, 4, 1::3] = gradient[:, :, 2]
        strain_displacement[:, 4, 2::3] = gradient[:, :, 1]
        strain_displacement[:, 5, 0::3] = gradient[:, :, 2]
        strain_displacement[:, 5, 2::3] = gradient[:, :, 0]
        # Apply the same B-bar on both sides of B.T * D * B.
        plane_correction = np.zeros((number_of_elements, 24), dtype=gradients.dtype)
        plane_correction[:, 0::3] = 0.5 * (mean_gradient_xy[:, :, 0] - gradient[:, :, 0])
        plane_correction[:, 1::3] = 0.5 * (mean_gradient_xy[:, :, 1] - gradient[:, :, 1])
        strain_displacement[:, :2, :] += plane_correction[:, None, :]
        integration_weight = (determinant[:, gauss_index] * weights[gauss_index] * force_assembly_scale)
        element_stiffness += np.einsum("emi,mn,enj,e->eij", strain_displacement, elasticity,
                                       strain_displacement, integration_weight, optimize=True)

    element_dofs = (3 * connectivity[:, :, None] + np.arange(3, dtype=np.int64)[None, None, :])
    element_dofs = element_dofs.reshape(number_of_elements, 24)
    row_indices = np.repeat(element_dofs[:, :, None], 24, axis=2).reshape(-1)
    column_indices = np.repeat(element_dofs[:, None, :], 24, axis=1).reshape(-1)
    stiffness = sp.coo_matrix((element_stiffness.reshape(-1), (row_indices, column_indices)),
                              shape=(3 * number_of_nodes, 3 * number_of_nodes)).tocsr()
    stiffness.sum_duplicates()
    stiffness.eliminate_zeros()
    return stiffness


class _ElasticInverseQuadratic(torch.autograd.Function):
    """First-order autograd rule for 0.5*r.T*K0_ff^{-1}*r."""

    @staticmethod
    def forward(ctx, residual_free, preconditioner):
        solution = preconditioner.solve(residual_free)
        ctx.save_for_backward(solution)
        return 0.5 * torch.dot(residual_free, solution)

    @staticmethod
    def backward(ctx, grad_output):
        solution, = ctx.saved_tensors
        # K0_ff is fixed and symmetric, hence dL/dr = K0_ff^{-1} r.
        return grad_output * solution, None


class ElasticStiffnessPreconditioner:
    """One-time sparse factorization of the free elastic stiffness matrix."""

    def __init__(self, stiffness, free_dof_mask):
        flat_mask = (free_dof_mask.detach().reshape(-1).cpu().numpy().astype(bool, copy=False))
        self.free_dof_indices = np.flatnonzero(flat_mask)
        if self.free_dof_indices.size == 0:
            raise ValueError("Elastic preconditioner has no free DOFs")
        if stiffness.shape != (flat_mask.size, flat_mask.size):
            raise ValueError("Elastic stiffness dimensions do not match the DOF mask")

        stiffness_free = stiffness[self.free_dof_indices][:, self.free_dof_indices]
        skew = stiffness_free - stiffness_free.transpose()
        maximum_entry = max(float(np.max(np.abs(stiffness_free.data))), 1.0)
        maximum_skew = (float(np.max(np.abs(skew.data))) if skew.nnz else 0.0)
        self.symmetry_error = maximum_skew / maximum_entry
        if self.symmetry_error > 1.0e-10:
            raise ValueError("K0_ff is not symmetric within tolerance: relative error = "
                             + str(self.symmetry_error))

        stiffness_free = (0.5 * (stiffness_free + stiffness_free.transpose())).tocsc()
        stiffness_free.sum_duplicates()
        stiffness_free.eliminate_zeros()

        diagonal = stiffness_free.diagonal()
        if (not np.all(np.isfinite(stiffness_free.data))
                or not np.all(np.isfinite(diagonal))):
            raise ValueError("K0_ff contains non-finite entries")
        if np.any(diagonal <= 0.0):
            raise ValueError("K0_ff must have a strictly positive diagonal")

        self.matrix = stiffness_free
        try:
            self.factorization = spla.splu(stiffness_free)
        except RuntimeError as error:
            raise ValueError("K0_ff is singular under the active hard constraints; "
                             "elastic preconditioning cannot be constructed") from error

        self.number_of_free_dofs = int(stiffness_free.shape[0])
        self.number_of_nonzeros = int(stiffness_free.nnz)
        self._first_solve_checked = False

    def solve(self, residual_free):
        """Return K0_ff^{-1} residual as a detached tensor."""
        if residual_free.dim() != 1:
            raise ValueError("The preconditioned residual must be one-dimensional")
        if residual_free.numel() != self.number_of_free_dofs:
            raise ValueError("Residual size does not match K0_ff")
        residual_numpy = np.ascontiguousarray(
            residual_free.detach().cpu().numpy(), dtype=np.float64)
        if not np.all(np.isfinite(residual_numpy)):
            raise ValueError("Non-finite free residual passed to K0_ff solve")
        solution_numpy = self.factorization.solve(residual_numpy)
        if not np.all(np.isfinite(solution_numpy)):
            raise ValueError("K0_ff solve returned non-finite values")

        if not self._first_solve_checked:
            solve_residual = self.matrix.dot(solution_numpy) - residual_numpy
            relative_error = np.linalg.norm(solve_residual) / max(np.linalg.norm(residual_numpy), 1.0)
            if relative_error > 1.0e-9:
                raise ValueError("K0_ff sparse solve failed its residual check: " + str(relative_error))
            self._first_solve_checked = True

        return torch.as_tensor(solution_numpy, dtype=residual_free.dtype, device=residual_free.device)

    def quadratic_loss(self, residual_free):
        """Evaluate 0.5*r_f.T*K0_ff^{-1}*r_f with its exact gradient."""
        return _ElasticInverseQuadratic.apply(residual_free, self)


def _evaluate_gauss_strain(U, conn, B_physical, mean_gradient_xy):
    """Return CPE4-style B-bar strains at the eight C3D8 Gauss points."""
    element_displacement = U[conn]
    displacement_gradient = torch.einsum(
        'eai,egaj->egij', element_displacement, B_physical)
    strain = 0.5 * (
        displacement_gradient + displacement_gradient.transpose(-1, -2))

    # Plane B-bar: distribute mean(v)-v equally to xx and yy, with
    # v=eps_xx+eps_yy. This is a 1/2 correction, NOT the 3-D 1/3 projection.
    # eps_zz stays zero under the plane-strain displacement constraint;
    # plastic eps_p_zz and stress sigma_zz may still be nonzero in 3-D J2.
    mean_trace_xy = torch.einsum(
        'eai,eai->e', element_displacement[..., :2], mean_gradient_xy)
    correction = 0.5 * (
        mean_trace_xy[:, None] - strain[..., 0, 0] - strain[..., 1, 1])
    plane_identity = torch.diag(U.new_tensor([1.0, 1.0, 0.0]))
    # Out-of-place addition retains the full gradient through the mean strain.
    return strain + correction[:, :, None, None] * plane_identity


def _radial_return_all_points(strain, eps_p, PEEQ, alpha):
    """Apply the existing pointwise J2 update independently at every GP."""
    tensor_shape = strain.shape
    scalar_shape = strain.shape[:2]
    flat_results = RadialReturn(strain.reshape(-1, 3, 3), eps_p.reshape(-1, 3, 3),
                                PEEQ.reshape(-1), alpha.reshape(-1, 3, 3), KINEMATIC)
    return (flat_results[0].reshape(tensor_shape),
            flat_results[1].reshape(scalar_shape),
            flat_results[2].reshape(tensor_shape),
            flat_results[3].reshape(tensor_shape))


# FEM internal force
def FE_Internal_Force_Gauss(U, N_element, conn, Ele_info, eps_p, PEEQ, alpha, OUTPUT=False, force_assembly_scale=1.0):
    """Assemble differentiable internal force in the active unit system.
    ''U'', ''Ele_info'' and all constitutive variables may be physical or
    dimensionless as long as they use one consistent system.  The optional
    ''force_assembly_scale'' converts the natural 3-D dimensionless force
    scale, ''sigma_ref * L_ref**2'', to the plane-strain reference force
    ''sigma_ref * L_ref * thickness''.
    """
    B_physical, detJ, gauss_weights = unpack_quadrature(Ele_info, conn)
    mean_gradient_xy = Ele_info[3]
    strain = _evaluate_gauss_strain(U, conn, B_physical, mean_gradient_xy)

    # Each trial starts from the internal state committed at the previous step.
    eps_p_new, PEEQ_new, alpha_new, stress = _radial_return_all_points(strain, eps_p, PEEQ, alpha)

    integration_weights = detJ * gauss_weights.unsqueeze(0)
    element_force_at_gauss = torch.einsum('egaj,egij->egai', B_physical, stress)
    # Work-conjugate Bbar.T * sigma for the same in-plane strain correction.
    plane_gradient_correction = torch.cat((
        mean_gradient_xy[:, None, :, :] - B_physical[..., :2],
        torch.zeros_like(B_physical[..., :1])), dim=-1)
    mean_stress_xy = 0.5 * (stress[..., 0, 0] + stress[..., 1, 1])
    element_force_at_gauss = (element_force_at_gauss
        + mean_stress_xy[:, :, None, None] * plane_gradient_correction)
    element_force = torch.sum(element_force_at_gauss * integration_weights[:, :, None, None], dim=1)
    element_force = element_force * force_assembly_scale

    global_force = torch.zeros( (U.shape[0],3) , dtype=U.dtype , device=U.device )
    global_force = torch.index_add( global_force , 0 , conn.reshape(-1) , element_force.reshape(-1,3) )

    if not OUTPUT:
        return global_force
    return global_force , [ strain , stress , eps_p_new , PEEQ_new , alpha_new ]


# Radial return
def RadialReturn( eps_1 , ep_in , PEEQ_in , alpha_in , KINEMATIC ):
    # Shear modulus
    mu = YM / ( 2. * ( 1. + PR ) )

    # Initialize outputs
    ep_out = ep_in.clone()
    PEEQ_out = PEEQ_in.clone()
    alpha_out = alpha_in.clone()

    # Current flow stress
    flow_stress = FlowStress( PEEQ_out )

    # Elastic guess.  The configured identity may have one entry per element;
    # broadcast its first tensor to the flattened element/Gauss-point batch.
    identity_points = identity[0:1].expand(eps_1.shape[0], -1, -1)
    sigma_trial = stressLE(eps_1 - ep_in, YM, PR, identity_points)
    hydro , deviatoric = decomposition(sigma_trial, identity_points)
    if not KINEMATIC:
        trial_s_eff = MisesStress( deviatoric )
    else:
        _ , alpha_deviatoric = decomposition(alpha_out, identity_points)
        # A J2 back stress is deviatoric.  Projecting the committed value also
        # prevents a spurious hydrostatic part from contaminating the yield
        # function after restart or migration from an older result.
        alpha_out = alpha_deviatoric.clone()
        trial_s_eff = MisesStress( deviatoric - alpha_deviatoric )
    sig_1 = sigma_trial.clone()

    # Check for yielding
    yield_flag = ( trial_s_eff > flow_stress ) # if True, yielding has occurred

    dPEEQ = 0. * trial_s_eff[ yield_flag ] # Initialize as array

    magic_number = np.sqrt(2./3.)
    if len(dPEEQ) > 0: # If at least one point is yielding
        # print('************************************* YIELDING OCCURRED! *********************')
        # Radial return

        if not KINEMATIC:
            # Specializes to linear isotropic hardening
            for itr in range( Num_Newton_itr ):
                H_curr = HardeningModulus( PEEQ_out[yield_flag] ) # Current hardening modulus

                # Newton update
                c_pl = ( trial_s_eff[yield_flag] - flow_stress[yield_flag] - 3. * mu * dPEEQ ) / ( 3. * mu + H_curr )
                dPEEQ = dPEEQ + c_pl


                # Scale deviatoric part
                scaler = 1. - 3. * mu * dPEEQ / trial_s_eff[yield_flag]
                dev_new = torch.einsum( 'ijk,i->ijk' , deviatoric[yield_flag] , scaler )

                # Update internal variables
                ep_out[yield_flag] = ep_out[yield_flag] + 1.5 * torch.einsum( 'ijk,i->ijk' , deviatoric[yield_flag] , 1. / trial_s_eff[yield_flag] * c_pl )
                PEEQ_out[yield_flag] = PEEQ_out[yield_flag] + c_pl
                flow_stress[yield_flag] = FlowStress( PEEQ_out[yield_flag] )

                # # Sanity check
                # err = MisesStress( dev_new ) - flow_stress[yield_flag]
                # print( torch.mean(err).detach().numpy() )
            # Update full stress tensor
            sig_1[yield_flag] = hydro[yield_flag] + dev_new
        else:
            # Specializes to linear kinematic hardening
            C = HardeningModulus( PEEQ_out[yield_flag] )

            # Relative trial deviatoric stress and radial return direction.
            # With Prager hardening this direction remains fixed throughout
            # the local correction.
            xi = deviatoric - alpha_out
            norm_xi = torch.sqrt( torch.einsum( 'ijk,ijk->i' , xi , xi ) )
            inverse_norm_xi = 1. / torch.clamp(norm_xi, min=1.0e-30)
            n = torch.einsum('ijk,i->ijk', xi, inverse_norm_xi)[yield_flag]

            # Compute plastic multiplier increment
            f_trial = (norm_xi[yield_flag] - magic_number * flow_stress[yield_flag])
            d_gamma = f_trial / ( 2*mu + 2.*C / 3. )

            # Update internal variables
            PEEQ_out[yield_flag] = PEEQ_out[yield_flag] + magic_number * d_gamma
            ep_out[yield_flag] = ep_out[yield_flag] + torch.einsum('ijk,i->ijk', n , d_gamma )

            # Linear Prager hardening: d(alpha)=(2/3) C d(eps_p).
            # The previous code used the full stress direction here, which
            # introduced a hydrostatic back stress and violated consistency.
            alpha_increment = 2. * C * d_gamma / 3.
            alpha_out[yield_flag] = (alpha_out[yield_flag] + torch.einsum('ijk,i->ijk', n, alpha_increment))

            # Update full stress tensor
            sig_1[yield_flag] = stressLE(eps_1[yield_flag] - ep_out[yield_flag], YM, PR, identity_points[yield_flag] )

            # # Sanity check for shifted J2 consistency
            # _, dev_new = decomposition(sig_1[yield_flag], identity)
            # _, alpha_new = decomposition(alpha_out[yield_flag], identity)
            # err = torch.abs(
            #     MisesStress(dev_new - alpha_new)
            #     - FlowStress(PEEQ_out[yield_flag]))
            # print(torch.max(err).cpu().detach().numpy())
    return ep_out , PEEQ_out , alpha_out , sig_1



