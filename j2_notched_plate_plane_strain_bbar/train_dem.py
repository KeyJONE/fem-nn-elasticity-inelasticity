"""One-point dimensionless DEM for the displacement-controlled notched plate.

Incremental energy and centroid integration follow He et al. (2023),
https://doi.org/10.1016/j.ijplas.2023.103531 .
All coordinates, strains and stresses used during optimization are dimensionless.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from train_nfem_ep import BuildJ2Normalization, NNFEMResidualMethod
from abaqus_mesh import setup_domain
from bbar_fem import RadialReturn
from displacement_network import NeuralNet


ROOT = Path(__file__).resolve().parent


def centroid_rule(nodes, connectivity):
    """Return Hex8 physical shape gradients and volume weights in scaled coordinates."""
    dN = nodes.new_tensor([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                           [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]]) / 8
    jacobian = nodes[connectivity].transpose(1, 2) @ dN
    det = torch.linalg.det(jacobian)
    if torch.any(det <= 0):
        raise ValueError("Non-positive center Jacobian in the Hex8 mesh.")
    return dN @ torch.linalg.inv(jacobian), 8 * det


def incremental_energy(u, connectivity, gradients, volumes, history, hardening):
    """Evaluate He's isotropic J2 potential for a trial displacement and committed state."""
    grad_u = u[connectivity].transpose(1, 2) @ gradients
    strain = (grad_u + grad_u.transpose(1, 2)) * 0.5
    ep_old, p_old, alpha_old = history
    ep, p, alpha, stress = RadialReturn(strain, ep_old, p_old, alpha_old, False)
    elastic = 0.5 * torch.einsum("eij,eij->e", stress, strain - ep)
    plastic_work = torch.einsum("eij,eij->e", stress, ep - ep_old)
    density = elastic + 0.5 * hardening * p.square() + plastic_work - hardening * p * (p - p_old)
    return torch.sum(volumes * density), stress, (ep, p, alpha)


def run(output_dir, adam_epochs=5000, lbfgs_iterations=5000, lbfgs_evaluations=1250):
    domain = setup_domain(str(ROOT / "data" / "notched_plate"), [.5, .5, 1.])
    material = dict(young_modulus=200., poisson_ratio=.2, yield_stress=.3, kinematic=False,
                    flow_stress=lambda p: .3 + 22.22222 * p, hardening_modulus=lambda p: 22.22222,
                    newton_iterations=1)
    scales = BuildJ2Normalization(domain, material, reference_displacement=.01)
    network = NeuralNet(2, 2, [60] * 5, "tanh", retrain_seed=1234)
    # Reuse the plane-strain network, hard displacement conditions and scaled J2 material.
    model = NNFEMResidualMethod(network, domain, material, scales)
    connectivity = model.connectivity
    gradients, volumes = centroid_rule(model.nodes_dimensionless, connectivity)
    # In scaled coordinates dV scales with L_ref^3. This factor gives Pi/(F_ref U_ref).
    volumes = volumes * scales["force_assembly_scale"]
    hardening = material["hardening_modulus"](0.) * scales["strain_ref"] / scales["stress_ref"]
    zero = model.nodes.new_zeros((len(connectivity), 3, 3))
    history = (zero, zero.new_zeros(len(connectivity)), zero)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for step, imposed in enumerate((.01, 0., -.01), start=1):
        # The network and plastic history are carried over. Both optimizers restart.
        adam = torch.optim.Adam(network.parameters(), lr=1.e-3)
        milestones = [int(.4 * adam_epochs), int(.7 * adam_epochs)]
        scheduler = torch.optim.lr_scheduler.MultiStepLR(adam, milestones=milestones, gamma=.1)
        lbfgs = torch.optim.LBFGS(network.parameters(), lr=1., max_iter=lbfgs_iterations,
                                  max_eval=lbfgs_evaluations, history_size=50, tolerance_grad=1.e-8,
                                  tolerance_change=1.e-12, line_search_fn="strong_wolfe")

        def closure():
            network.zero_grad()
            energy, _, _ = incremental_energy(model.getUP(imposed), connectivity, gradients,
                                              volumes, history, hardening)
            energy.backward()
            return energy

        for _ in range(adam_epochs):
            adam.step(closure)
            scheduler.step()
        lbfgs.step(closure)
        with torch.no_grad():
            displacement = model.getUP(imposed)
            energy, stress, history = incremental_energy(displacement, connectivity, gradients,
                                                         volumes, history, hardening)
        # File units: coordinates and displacement in m, stress in GPa, strains dimensionless.
        np.savez_compressed(output_dir / f"dem_step_{step:02d}.npz",
                            coordinates=model.nodes.cpu().numpy(), connectivity=connectivity.cpu().numpy(),
                            displacement=displacement.cpu().numpy() * scales["displacement_ref"],
                            stress_center=stress.cpu().numpy() * scales["stress_ref"],
                            plastic_strain_center=history[0].cpu().numpy() * scales["strain_ref"],
                            peeq_center=history[1].cpu().numpy() * scales["strain_ref"],
                            applied_displacement=imposed, dimensionless_energy=energy.item())
        torch.save(network.state_dict(), output_dir / f"dem_model_step_{step:02d}.pt")
        print(f"Step {step}: imposed displacement {imposed:g} m, dimensionless energy {energy.item():.12g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dem_results")
    run(parser.parse_args().output_dir)
