"""
@author: Zilong Zhang
10/09/2026
Dimensionless NN-FEM residual solver for plane-strain
Elastoplastic plate with a hole
Displacement boundary
15/10/2026 Update
"""

import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"

import argparse
import random
import time
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import torch
import torch.optim as optim
from matplotlib.collections import LineCollection
from readinp_3D import setup_domain
from subNN import NeuralNet, TensorVonMisesStress
from subFEM import AssembleElasticStiffnessHex, ConfigureFEMMaterial, ElasticStiffnessPreconditioner, \
                   FE_Internal_Force_Gauss, GaussToElementAverage, GaussToNodalHex, Prep_B_physical_Hex
from subPFIG import PlotEquivalentPlasticStrain, PlotFEMMesh, PlotFinalSolution, PlotStressComponents


if torch.cuda.is_available():
    print("CUDA is available, running on GPU")
    dev = torch.device("cuda")
    torch.set_default_tensor_type("torch.cuda.DoubleTensor")
else:
    print("CUDA not available, running on CPU")
    dev = torch.device("cpu")
    torch.set_default_dtype(torch.float64)

seed = 1234
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True)


class NNFEMResidualMethod:
    """Train the neural displacement field using the discrete FE residual."""
    def __init__(self, network, domain, material, normalization):
        self.network = network.to(dev)
        self.domain = domain
        self.normalization = dict(normalization)
        self.nodes = domain["Nodes"].to(dev)
        self.connectivity = domain["EleConn"].to(dev)
        self.free_dof_mask = BuildFreeDofMask(self.nodes)

        coordinate_origin = self.nodes.new_tensor(normalization["coordinate_origin"])
        self.nodes_dimensionless = ((self.nodes - coordinate_origin) / normalization["length_ref"])
        self.external_force = torch.zeros((domain["nN"], 3), dtype=self.nodes.dtype, device=self.nodes.device)
        self.displacement_scale = normalization["displacement_ref"]
        self.strain_scale = normalization["strain_ref"]
        self.stress_scale = normalization["stress_ref"]
        self.force_scale = normalization["force_ref"]
        self.moment_scale = normalization["moment_ref"]
        self.force_assembly_scale = normalization["force_assembly_scale"]
        self.poisson_ratio = float(material["poisson_ratio"])

        coord_min = torch.min(self.nodes, dim=0)[0]
        coord_max = torch.max(self.nodes, dim=0)[0]
        span = coord_max - coord_min
        self.phix = (self.nodes[:, 0] - coord_min[0]) / span[0]
        self.phiy = (self.nodes[:, 1] - coord_min[1]) / span[1]
        dimensionless_min = torch.min(self.nodes_dimensionless[:, :2], dim=0)[0]
        dimensionless_max = torch.max(self.nodes_dimensionless[:, :2], dim=0)[0]
        self.balance_origin_dimensionless = (0.5 * (dimensionless_min + dimensionless_max))

        # The constitutive update is performed entirely in dimensionless variables.
        # PEEQ is strain-like, whereas alpha is the stress-like
        # back-stress tensor used by the present kinematic J2 implementation.
        def DimensionlessFlowStress(peeq_dimensionless):
            peeq_physical = peeq_dimensionless * self.strain_scale
            return (material["flow_stress"](peeq_physical) / self.stress_scale)

        def DimensionlessHardeningModulus(peeq_dimensionless):
            peeq_physical = peeq_dimensionless * self.strain_scale
            return (material["hardening_modulus"](peeq_physical) / material["young_modulus"])

        identity = torch.zeros((domain["nE"], 3, 3), dtype=self.nodes.dtype, device=self.nodes.device)
        identity[:, 0, 0] = 1.0
        identity[:, 1, 1] = 1.0
        identity[:, 2, 2] = 1.0
        ConfigureFEMMaterial(material["kinematic"], DimensionlessFlowStress,
                             DimensionlessHardeningModulus,
                             material["newton_iterations"], 1.0,
                             material["poisson_ratio"],
                             material["yield_stress"] / self.stress_scale, identity)

        self.last_residual = None
        self.last_support_reaction = None
        self.last_metrics = None
        self.elastic_preconditioner = None
        constrained_count = self.free_dof_mask.numel() - int(self.free_dof_mask.sum().item())
        print("NN-FEM residual solver: free DOFs =",
              int(self.free_dof_mask.sum().item()), ", constrained DOFs =", constrained_count)
        print("J2 dimensionless scales: L_ref =",
              normalization["length_ref"],
              ", sigma_ref =", self.stress_scale,
              ", epsilon_ref =", self.strain_scale,
              ", U_ref =", self.displacement_scale,
              ", F_ref =", self.force_scale,
              ", M_ref =", self.moment_scale)
        print("Dimensionless material: E_bar = 1.0, sigma_y0_bar =",
              material["yield_stress"] / self.stress_scale)

    def getUP(self, applied_displacement):
        """Evaluate dimensionless displacement with exact plate hole data.
        The plate has ux=0 on x=xmin, uy=0 on y=ymin,
        uy=applied_displacement on y=ymax, and uz=0 everywhere.
        """
        # Plane strain has only two independent displacements.
        # Removing the unused z input and uz output avoids permanently
        # zero-gradient network parameters in the optimizer.
        network_nodes = self.nodes_dimensionless[:, :2]
        raw_displacement = self.network(network_nodes)
        applied_displacement_dimensionless = (applied_displacement / self.displacement_scale)

        ux = self.phix * raw_displacement[:, 0]
        uy = (self.phiy * (1.0 - self.phiy) * raw_displacement[:, 1]
              + self.phiy * applied_displacement_dimensionless)
        uz = torch.zeros_like(ux)
        return torch.stack((ux, uy, uz), dim=1)

    def build_equilibrium_terms(self, residual):
        """Build globally normalized support-reaction balance terms.

        'residual' and 'external_force' are already normalized by the
        fixed full-history force scale 'F_ref'. The moment uses coordinates
        normalized by 'L_ref', and is therefore normalized by'M_ref = F_ref * L_ref'.
        Only Fx, Fy and Mz enter the plane-strain equilibrium loss;
        the full three-component support reaction is still retained for output.
        """
        constrained_dof_mask = ~self.free_dof_mask
        support_reaction = torch.where(constrained_dof_mask, residual, torch.zeros_like(residual))

        # In a displacement-driven problem there is no prescribed resultant load.
        # The imposed-displacement reaction and the remaining support
        # reactions must balance each other. Adding external_force keeps the
        # same expression valid if a known traction is introduced later.
        balanced_nodal_force = support_reaction + self.external_force
        global_force_balance = torch.sum(balanced_nodal_force[:, :2], dim=0)

        moment_arm = (self.nodes_dimensionless[:, :2] - self.balance_origin_dimensionless)
        global_moment_balance = torch.sum(moment_arm[:, 0] * balanced_nodal_force[:, 1] -
                                          moment_arm[:, 1] * balanced_nodal_force[:, 0])
        return support_reaction, global_force_balance, global_moment_balance

    def build_loss_terms(self, residual):
        """K0_ff uses the same fixed dimensionless coordinate, material and force scales as ’residual_free‘.
        Only the free-DOF FEM residual term is preconditioned; the existing global balance terms below
        are intentionally kept unchanged.
        """
        residual_free = residual[self.free_dof_mask]
        support_reaction, force_balance, moment_balance = self.build_equilibrium_terms(residual)

        # Optimize only the K0^{-1}-preconditioned free residual.
        # The reaction and moment terms remain available as diagnostics;
        # adding their unpreconditioned squares would weaken the spectral benefit.
        loss_fem_raw = 0.5 * torch.sum(residual_free ** 2)
        loss_fem = self.elastic_preconditioner.quadratic_loss(residual_free) # 1/2*(R^T)*(K^-1)*R
        loss_reaction_force = 0.5 * torch.sum(force_balance ** 2)
        loss_reaction_moment = 0.5 * moment_balance ** 2

        loss_total = loss_fem + + loss_reaction_force + loss_reaction_moment
        return {"residual_free": residual_free,
                "support_reaction": support_reaction,
                "force_balance": force_balance,
                "moment_balance": moment_balance,
                "loss_fem_raw": loss_fem_raw,
                "loss_fem": loss_fem,
                "loss_reaction_force": loss_reaction_force,
                "loss_reaction_moment": loss_reaction_moment,
                "loss_total": loss_total,}

    def update_residual_metrics(self, terms):
        residual_free = terms["residual_free"]
        support_reaction = terms["support_reaction"]
        force_balance = terms["force_balance"]
        moment_balance = terms["moment_balance"]
        residual_l2 = torch.norm(residual_free)
        residual_rms = torch.sqrt(torch.mean(residual_free ** 2))
        residual_inf = torch.max(torch.abs(residual_free))
        support_reaction_l2 = torch.norm(support_reaction[:, :2])
        self.last_metrics = {"loss": float(terms["loss_total"].detach().cpu().item()),
            "loss_fem": float(terms["loss_fem"].detach().cpu().item()),
            "loss_fem_raw": float(terms["loss_fem_raw"].detach().cpu().item()),
            "loss_reaction_force": float(terms["loss_reaction_force"].detach().cpu().item()),
            "loss_reaction_moment": float(terms["loss_reaction_moment"].detach().cpu().item()),
            "l2": float(residual_l2.detach().cpu().item()),
            "rms": float(residual_rms.detach().cpu().item()),
            "inf": float(residual_inf.detach().cpu().item()),
            "l2_physical": float((residual_l2 * self.force_scale).detach().cpu().item()),
            "rms_physical": float((residual_rms * self.force_scale).detach().cpu().item()),
            "inf_physical": float((residual_inf * self.force_scale).detach().cpu().item()),
            "support_reaction_l2": float(support_reaction_l2.detach().cpu().item()),
            "support_reaction_l2_physical": float((support_reaction_l2 * self.force_scale).detach().cpu().item()),
            "force_balance_x": float(force_balance[0].detach().cpu().item()),
            "force_balance_y": float(force_balance[1].detach().cpu().item()),
            "moment_balance_z": float(moment_balance.detach().cpu().item()),
            "force_balance_x_physical": float((force_balance[0] * self.force_scale).detach().cpu().item()),
            "force_balance_y_physical": float((force_balance[1] * self.force_scale).detach().cpu().item()),
            "moment_balance_z_physical": float((moment_balance * self.moment_scale).detach().cpu().item()),}

    def loss_function(self, applied_displacement, element_info, plastic_strain, peeq, back_stress):
        displacement = self.getUP(applied_displacement)
        internal_force = FE_Internal_Force_Gauss(displacement, self.domain["nE"], self.connectivity,
                                                 element_info, plastic_strain, peeq, back_stress, False,
                                                 self.force_assembly_scale)
        residual = internal_force - self.external_force
        terms = self.build_loss_terms(residual)
        self.last_residual = residual.detach()
        self.last_support_reaction = (terms["support_reaction"].detach())
        self.update_residual_metrics(terms)
        return terms["loss_total"]

    def train_model(self, displacement_schedule, num_epochs_adam, num_epochs_lbfgs, optimizer_adam, optimizer_lbfgs, step_callback=None):
        """Train with Adam followed by LBFGS and return results in memory."""
        if self.domain["CellType"] != 12:
            raise ValueError("The retained NN-FEM solver requires C3D8 elements")
        if (len(displacement_schedule) < 2
                or displacement_schedule[0] != 0.0
                or not np.all(np.isfinite(displacement_schedule))):
            raise ValueError(
                "Use [0.0, u_step1, ...] with finite total displacements")

        # Capture the original per-step settings before Adam's scheduler
        # changes its learning rate. Parameter tensors are NOT copied/reset.
        optimizer_templates = [(type(optimizer), dict(optimizer.defaults), [dict(group) for group in optimizer.param_groups])
            for optimizer in (optimizer_adam, optimizer_lbfgs)]

        parameter_count = sum(int(np.prod(parameter.shape)) for parameter in self.network.parameters())
        print("MLP network has", parameter_count, "parameters")
        print("Training with Adam followed by LBFGS")
        print("Optimization budget per load step: Adam epochs =",
              num_epochs_adam, ", LBFGS outer calls =", num_epochs_lbfgs,
              ", LBFGS max_iter/call =",
              optimizer_lbfgs.defaults["max_iter"],
              ", history_size =", optimizer_lbfgs.defaults["history_size"])
        torch.set_printoptions(precision=8)

        element_info = Prep_B_physical_Hex(self.nodes_dimensionless, self.connectivity, self.domain["nE"])
        gauss_point_count = int(element_info[0].shape[1])
        if gauss_point_count != 8:
            raise ValueError("C3D8 full integration requires exactly 8 Gauss points")
        print("C3D8 quadrature: 2 x 2 x 2 full integration (8 points)")

        # Assemble the reference elastic tangent once and reuse its sparse
        # factorization for every Adam/LBFGS evaluation and every load step.
        # This K0 is dimensionless (E_bar=1) and maps u_bar to F_bar, exactly
        # matching FE_Internal_Force_Gauss and the free residual used below.
        elastic_stiffness = AssembleElasticStiffnessHex(self.domain["nN"], self.connectivity, element_info,
                                                        1.0, self.poisson_ratio, self.force_assembly_scale)
        self.elastic_preconditioner = ElasticStiffnessPreconditioner(elastic_stiffness, self.free_dof_mask)
        print("Elastic K0_ff preconditioner: free DOFs =",
              self.elastic_preconditioner.number_of_free_dofs,
              ", nonzeros =",
              self.elastic_preconditioner.number_of_nonzeros,
              ", symmetry error =",
              self.elastic_preconditioner.symmetry_error)

        # Committed J2 state is stored independently at all eight Gauss
        # points in one fixed dimensionless system.  Never average these
        # history variables before passing them to the next load step.
        plastic_strain = self.nodes.new_zeros((self.domain["nE"], gauss_point_count, 3, 3))
        peeq = self.nodes.new_zeros((self.domain["nE"], gauss_point_count))
        back_stress = self.nodes.new_zeros((self.domain["nE"], gauss_point_count, 3, 3))

        training_start = time.time()
        output_time = 0.0
        final_result = None
        step_count = len(displacement_schedule) - 1

        for step in range(1, step_count + 1):
            applied_displacement = displacement_schedule[step]
            if step > 1:
                # Match the mixed-plane-strain solver: keep the trained
                # network and committed J2 state, discard optimizer history.
                # Adam restarts at its original lr; LBFGS gets fresh curvature
                # pairs for the new objective.  All hyperparameters stay fixed.
                optimizer_adam, optimizer_lbfgs = (optimizer_type([dict(group) for group in groups], **defaults)
                                                   for optimizer_type, defaults, groups in optimizer_templates)
            print("Step", step, "/", step_count, ", applied displacement =", applied_displacement)
            print("Step optimizer learning rates: Adam =", optimizer_adam.param_groups[0]["lr"],
                  ", LBFGS =", optimizer_lbfgs.param_groups[0]["lr"])

            loss_history = {"iter": [],
                            "stage": [],       # 1 = Adam, 2 = LBFGS inner iteration
                            "loss_total": [],
                            "loss_fem": [],
                            "loss_fem_raw": [],
                            "loss_reaction_force": [],
                            "loss_reaction_moment": [],
                            "residual_l2": [],
                            "residual_rms": [],
                            "residual_inf": [],
                            "force_balance_x": [],
                            "force_balance_y": [],
                            "moment_balance_z": [],}

            def record_loss(iteration, stage, loss):
                loss_history["iter"].append(iteration)
                loss_history["stage"].append(stage)
                loss_history["loss_total"].append(loss.item())
                loss_history["loss_fem"].append(self.last_metrics["loss_fem"])
                loss_history["loss_fem_raw"].append(self.last_metrics["loss_fem_raw"])
                loss_history["loss_reaction_force"].append(self.last_metrics["loss_reaction_force"])
                loss_history["loss_reaction_moment"].append(self.last_metrics["loss_reaction_moment"])
                loss_history["residual_l2"].append(self.last_metrics["l2"])
                loss_history["residual_rms"].append(self.last_metrics["rms"])
                loss_history["residual_inf"].append(self.last_metrics["inf"])
                loss_history["force_balance_x"].append(self.last_metrics["force_balance_x"])
                loss_history["force_balance_y"].append(self.last_metrics["force_balance_y"])
                loss_history["moment_balance_z"].append(self.last_metrics["moment_balance_z"])

            print_freq = 100
            print_start = time.time()
            global_iter = 0

            # Adam first locates a useful basin.  Build the scheduler only
            # when Adam is active so a zero-epoch run cannot create duplicate
            # [0, 0] milestones and change the learning rate prematurely.
            scheduler = None
            if num_epochs_adam > 0:
                milestones = sorted({milestone for milestone in (int(0.4 * num_epochs_adam), int(0.7 * num_epochs_adam))
                                     if 0 < milestone < num_epochs_adam})
                scheduler = optim.lr_scheduler.MultiStepLR(optimizer_adam, milestones=milestones, gamma=0.1)

            self.network.train()
            if self.nodes.is_cuda:
                torch.cuda.synchronize(self.nodes.device)
            adam_start = time.perf_counter()
            for epoch in range(num_epochs_adam):
                optimizer_adam.zero_grad()
                loss = self.loss_function(applied_displacement, element_info, plastic_strain, peeq, back_stress)
                loss.backward()
                optimizer_adam.step()
                if scheduler is not None:
                    scheduler.step()

                global_iter += 1
                record_loss(global_iter, 1, loss)

                if (epoch + 1) % print_freq == 0:
                    elapsed = time.time() - print_start
                    print(f"[ADAM] Epoch {epoch + 1:04d} | "
                          f"total={loss.item():.3e}, "
                          f"fem_pc={self.last_metrics['loss_fem']:.3e}, "
                          f"fem_raw={self.last_metrics['loss_fem_raw']:.3e}, "
                          f"RF={self.last_metrics['loss_reaction_force']:.3e}, "
                          f"RM={self.last_metrics['loss_reaction_moment']:.3e}, "
                          f"||Rbar_f||2={self.last_metrics['l2']:.3e}, "
                          f"||Rbar_f||inf={self.last_metrics['inf']:.3e}, "
                          f"Fbar=({self.last_metrics['force_balance_x']:.3e}, "
                          f"{self.last_metrics['force_balance_y']:.3e}), "
                          f"Mbar_z={self.last_metrics['moment_balance_z']:.3e}, "
                          f"time={elapsed:.2f}s")
                    print_start = time.time()

            if self.nodes.is_cuda:
                torch.cuda.synchronize(self.nodes.device)
            adam_seconds = time.perf_counter() - adam_start
            lbfgs_start = time.perf_counter()

            # LBFGS
            if num_epochs_lbfgs > 0:
                self.network.train()
                it_lbfgs = 0

                def closure():
                    nonlocal it_lbfgs, global_iter
                    optimizer_lbfgs.zero_grad()
                    loss = self.loss_function(applied_displacement, element_info, plastic_strain, peeq, back_stress)
                    loss.backward()

                    it_lbfgs += 1
                    global_iter += 1
                    record_loss(global_iter, 2, loss)
                    # Strong-Wolfe may evaluate the closure several times per
                    # accepted iteration.  Save every evaluation, but limit
                    # console I/O to avoid slowing down the line search.
                    if it_lbfgs <= 5 or it_lbfgs % 25 == 0:
                        print(f"[LBFGS-eval] eval={it_lbfgs:06d} | "
                              f"total={loss.item():.3e}, "
                              f"fem_pc={self.last_metrics['loss_fem']:.3e}, "
                              f"fem_raw={self.last_metrics['loss_fem_raw']:.3e}, "
                              f"RF={self.last_metrics['loss_reaction_force']:.3e}, "
                              f"RM={self.last_metrics['loss_reaction_moment']:.3e}, "
                              f"||Rbar_f||2={self.last_metrics['l2']:.3e}, "
                              f"||Rbar_f||inf={self.last_metrics['inf']:.3e}, "
                              f"Fbar=({self.last_metrics['force_balance_x']:.3e}, "
                              f"{self.last_metrics['force_balance_y']:.3e}), "
                              f"Mbar_z={self.last_metrics['moment_balance_z']:.3e}")
                    return loss

                print_start = time.time()
                for epoch_lbfgs in range(num_epochs_lbfgs):
                    optimizer_lbfgs.step(closure)
                    if ((epoch_lbfgs + 1) % print_freq == 0 or epoch_lbfgs + 1 == num_epochs_lbfgs):
                        elapsed = time.time() - print_start
                        print(f"[LBFGS] Epoch {epoch_lbfgs + 1:04d} | "
                              f"inner iters so far={it_lbfgs:06d}, "
                              f"time={elapsed:.2f}s")
                        print_start = time.time()

            if self.nodes.is_cuda:
                torch.cuda.synchronize(self.nodes.device)
            lbfgs_seconds = time.perf_counter() - lbfgs_start
            lbfgs_state = optimizer_lbfgs.state.get(next(self.network.parameters()), {})
            timing = {"adam_seconds": adam_seconds,
                      "lbfgs_seconds": lbfgs_seconds,
                      "optimizer_seconds": adam_seconds + lbfgs_seconds,
                      "adam_updates": num_epochs_adam,
                      "lbfgs_iterations": int(lbfgs_state.get("n_iter", 0)),
                      "lbfgs_function_evaluations": int(lbfgs_state.get("func_evals", 0))}
            print("Step optimization timing:", timing)

            for key in loss_history:
                loss_history[key] = np.asarray(loss_history[key]).reshape(-1, 1)

            with torch.no_grad():
                displacement = self.getUP(applied_displacement)
                internal_force, data = FE_Internal_Force_Gauss(displacement, self.domain["nE"], self.connectivity,
                                                               element_info, plastic_strain, peeq, back_stress, True,
                                                               self.force_assembly_scale)
                residual = internal_force - self.external_force
                # Reuse exactly the same globally normalized free-DOF,
                # reaction-force and reaction-moment terms as optimization.
                terms = self.build_loss_terms(residual)
                self.last_residual = residual.detach()
                self.last_support_reaction = (terms["support_reaction"].detach())
                self.update_residual_metrics(terms)

            print("Final support balance (dimensionless): Fx =",
                  self.last_metrics["force_balance_x"],
                  ", Fy =", self.last_metrics["force_balance_y"],
                  ", Mz =", self.last_metrics["moment_balance_z"])
            print("Final support balance (physical): Fx =",
                  self.last_metrics["force_balance_x_physical"],
                  ", Fy =", self.last_metrics["force_balance_y_physical"],
                  ", Mz =", self.last_metrics["moment_balance_z_physical"])

            # Preserve Gauss-point history and the existing element-average outputs.
            # Material-field plots use separately recovered nodal values below.
            strain_element = GaussToElementAverage(data[0], element_info)
            stress_element = GaussToElementAverage(data[1], element_info)
            plastic_strain_element = GaussToElementAverage(data[2], element_info)
            peeq_element = GaussToElementAverage(data[3], element_info)
            back_stress_element = GaussToElementAverage(data[4], element_info)
            mises_gauss = TensorVonMisesStress(data[1])
            mises_element = GaussToElementAverage(mises_gauss, element_info)

            # Match FEM_simulation: extrapolate stress components to nodes and
            # average shared-node contributions; compute Mises afterwards.
            stress_nodal = GaussToNodalHex(data[1], element_info, self.connectivity, self.domain["nN"])
            peeq_nodal = GaussToNodalHex(data[3], element_info, self.connectivity, self.domain["nN"])
            mises_nodal = TensorVonMisesStress(stress_nodal)

            final_result = {"step": step,
                            "quadrature_rule": "C3D8_2x2x2_full",
                            "gauss_point_count": gauss_point_count,
                            "applied_displacement": applied_displacement,
                            "applied_displacement_dimensionless": (applied_displacement / self.displacement_scale),
                            # Public result fields remain physical so plots and exported
                            # result files require no unit conversion.
                            "displacement": (displacement * self.displacement_scale).detach(),
                            "residual": (residual * self.force_scale).detach(),
                            "support_reaction": (terms["support_reaction"] * self.force_scale).detach(),
                            "global_force_balance": (terms["force_balance"] * self.force_scale).detach(),
                            "global_moment_balance": (terms["moment_balance"] * self.moment_scale).detach(),
                            "strain": (strain_element * self.strain_scale).detach(),
                            "stress": (stress_element * self.stress_scale).detach(),
                            "plastic_strain": (plastic_strain_element * self.strain_scale).detach(),
                            "peeq": (peeq_element * self.strain_scale).detach(),
                            "back_stress": (back_stress_element * self.stress_scale).detach(),
                            "mises": (mises_element * self.stress_scale).detach(),
                            "stress_nodal": (stress_nodal * self.stress_scale).detach(),
                            "mises_nodal": (mises_nodal * self.stress_scale).detach(),
                            "peeq_nodal": (peeq_nodal * self.strain_scale).detach(),
                            "strain_gauss": (data[0] * self.strain_scale).detach(),
                            "stress_gauss": (data[1] * self.stress_scale).detach(),
                            "plastic_strain_gauss": (data[2] * self.strain_scale).detach(),
                            "peeq_gauss": (data[3] * self.strain_scale).detach(),
                            "back_stress_gauss": (data[4] * self.stress_scale).detach(),
                            "mises_gauss": (mises_gauss * self.stress_scale).detach(),
                            "gauss_detJ_dimensionless": element_info[1].detach(),
                            "gauss_weights": element_info[2].detach(),
                            "displacement_dimensionless": displacement.detach(),
                            "residual_dimensionless": residual.detach(),
                            "support_reaction_dimensionless": (terms["support_reaction"].detach()),
                            "global_force_balance_dimensionless": (terms["force_balance"].detach()),
                            "global_moment_balance_dimensionless": (terms["moment_balance"].detach()),
                            "strain_dimensionless": strain_element.detach(),
                            "stress_dimensionless": stress_element.detach(),
                            "plastic_strain_dimensionless": (plastic_strain_element.detach()),
                            "peeq_dimensionless": peeq_element.detach(),
                            "back_stress_dimensionless": back_stress_element.detach(),
                            "strain_gauss_dimensionless": data[0].detach(),
                            "stress_gauss_dimensionless": data[1].detach(),
                            "plastic_strain_gauss_dimensionless": data[2].detach(),
                            "peeq_gauss_dimensionless": data[3].detach(),
                            "back_stress_gauss_dimensionless": data[4].detach(),
                            "normalization": dict(self.normalization),
                            "loss_history": loss_history,
                            "equilibrium_metrics": dict(self.last_metrics),
                            "timing": timing,}
            # Commit once after optimization, never inside Adam/LBFGS trials.
            # Keep output tensors separate from the next step's material state.
            plastic_strain = data[2].detach().clone()
            peeq = data[3].detach().clone()
            back_stress = data[4].detach().clone()

            if step_callback is not None:
                output_start = time.time()
                step_callback(final_result)
                output_time += time.time() - output_start

        print("Training time: %.4f" % (time.time() - training_start - output_time))
        return final_result


def BuildFreeDofMask(nodes):
    """Return the free-DOF mask implied by boundary constraints."""
    coord_min = torch.min(nodes, dim=0)[0]
    coord_max = torch.max(nodes, dim=0)[0]
    span = coord_max - coord_min
    tolerance = torch.clamp(torch.max(span) * 1.0e-8, min=1.0e-12)

    on_x_min = torch.abs(nodes[:, 0] - coord_min[0]) <= tolerance
    on_y_min = torch.abs(nodes[:, 1] - coord_min[1]) <= tolerance
    on_y_max = torch.abs(nodes[:, 1] - coord_max[1]) <= tolerance

    free_dof_mask = torch.ones((nodes.shape[0], 3), dtype=torch.bool, device=nodes.device)
    free_dof_mask[on_x_min, 0] = False
    free_dof_mask[on_y_min | on_y_max, 1] = False
    free_dof_mask[:, 2] = False
    return free_dof_mask

def BuildJ2Normalization(domain, material, reference_displacement=None):
    """Build one fixed set of reference scales for the full load history.
    The displacement-controlled J2 problem uses
        L_ref       = max(Lx, Ly)
        sigma_ref   = E * U_reference / L_ref
        eps_ref     = sigma_ref / E
        U_ref       = eps_ref * L_ref
        F_ref       = sigma_ref * L_ref * thickness
        M_ref       = F_ref * L_ref
    All scales remain fixed throughout training
    so that committed plastic history does not need to be rescaled.
    """
    nodes = domain["Nodes"]
    coordinate_min = torch.min(nodes, dim=0)[0]
    coordinate_max = torch.max(nodes, dim=0)[0]
    span = coordinate_max - coordinate_min

    length_ref = float(torch.max(span[:2]).item())
    thickness = float(span[2].item())
    young_modulus = float(material["young_modulus"])

    load_stress = young_modulus * reference_displacement / length_ref
    stress_ref = load_stress
    strain_ref = stress_ref / young_modulus
    displacement_ref = strain_ref * length_ref
    force_ref = stress_ref * length_ref * thickness
    moment_ref = force_ref * length_ref

    return {"coordinate_origin": tuple(float(value) for value in coordinate_min.cpu().tolist()),
            "length_ref": length_ref,
            "stress_ref": stress_ref,
            "strain_ref": strain_ref,
            "displacement_ref": displacement_ref,
            "force_ref": force_ref,
            "moment_ref": moment_ref,
            # Normalizing all three coordinates by L_ref naturally produces the
            # 3-D force scale sigma_ref*L_ref^2.  This factor converts it to the
            # plane-strain scale sigma_ref*L_ref*thickness.
            "force_assembly_scale": length_ref / thickness,}


def OutputLoadStep(step_result, save_model=True):
    """Plot and export the committed current step before the next step."""
    # Display each load step after its results have been saved.
    # Close that step's figure windows to continue to the next load step.
    step = int(step_result["step"])
    # Save the current fields and network before plotting; later load
    # steps must not overwrite this step's data with the final network.
    step_data = {key: value.detach().cpu().numpy() for key, value in step_result.items() if torch.is_tensor(value)}

    step_data.update({"step": step,
                      "quadrature_rule": step_result["quadrature_rule"],
                      "gauss_point_count": step_result["gauss_point_count"],
                      "applied_displacement": step_result["applied_displacement"],
                      "coordinates": domain["Nodes"].detach().cpu().numpy(),
                      "connectivity": domain["EleConn"].detach().cpu().numpy(),
                      "connectivity_index_base": 0,
                      "sigma_xx": step_data["stress"][:, 0, 0],
                      "sigma_yy": step_data["stress"][:, 1, 1],
                      "sigma_xy": step_data["stress"][:, 0, 1], })
    for group in ("normalization", "loss_history", "equilibrium_metrics", "timing"):
        step_data.update({group + "_" + key: value for key, value in step_result[group].items()})
    result_output_file = os.path.join(result_directory, "NNFEM_Step{}_Results.npz".format(step))
    np.savez_compressed(result_output_file, **step_data)
    print("Saved current-step fields: " + result_output_file)
    if save_model:
        model_output_file = os.path.join(model_directory, "NNFEM_TrainedModel_Step {}".format(step))
        torch.save(nn_fem.network.state_dict(), model_output_file)
        print("Saved current-step model: " + model_output_file)

    solution_figure = PlotFinalSolution(domain, step_result)
    solution_output_file = os.path.join(figure_directory, "NNFEM_Step{}_Solution.png".format(step))
    solution_figure.savefig(solution_output_file, dpi=300, bbox_inches="tight")
    print("Saved existing solution plot to " + solution_output_file)
    if not show_plots:
        plt.close(solution_figure)
    stress_figure = PlotStressComponents(domain, step_result,
                                         os.path.join(figure_directory, "NNFEM_Step{}_Stress_Components.png".format(step)),
                                         method_label="NN-FEM")
    if not show_plots:
        plt.close(stress_figure)
    peeq_figure = PlotEquivalentPlasticStrain(domain, step_result,
                                              os.path.join(figure_directory, "NNFEM_Step{}_Equivalent_Plastic_Strain.png".format(step)),
                                              method_label="NN-FEM")
    if not show_plots:
        plt.close(peeq_figure)

    # Export physical in-plane nodal displacement on the z=0 plane to MATLAB.
    # Each row of coordinates corresponds to the same row of displacement.
    from scipy.io import savemat

    node_coordinates = domain["Nodes"].detach().cpu().numpy()
    nodal_displacement = (step_result["displacement"].detach().cpu().numpy())
    if node_coordinates.shape != nodal_displacement.shape:
        raise ValueError("Node coordinates and displacement results have different "
                         "dimensions and cannot be exported to MATLAB")

    z_span = float(np.ptp(node_coordinates[:, 2]))
    z_tolerance = max(1.0e-10 * max(z_span, 1.0), 1.0e-12)
    on_z_zero = np.isclose(node_coordinates[:, 2], 0.0, rtol=0.0, atol=z_tolerance)
    if not np.any(on_z_zero):
        raise ValueError("No nodes were found on the z=0 plane for MATLAB export")

    surface_node_id = np.flatnonzero(on_z_zero) + 1
    surface_coordinates = node_coordinates[on_z_zero, :2]
    surface_displacement = nodal_displacement[on_z_zero, :2]
    sort_order = np.lexsort((surface_coordinates[:, 1], surface_coordinates[:, 0]))
    surface_node_id = surface_node_id[sort_order]
    surface_coordinates = surface_coordinates[sort_order]
    surface_displacement = surface_displacement[sort_order]

    displacement_mat_file = os.path.join(result_directory, "NNFEM_Step{}_Displacement_z0.mat".format(int(step_result["step"])))
    savemat(displacement_mat_file,
            {"node_id": surface_node_id.reshape(-1, 1),
             "coordinates": surface_coordinates,
             "displacement": surface_displacement,
             "x": surface_coordinates[:, 0:1],
             "y": surface_coordinates[:, 1:2],
             "Ux": surface_displacement[:, 0:1],
             "Uy": surface_displacement[:, 1:2],
             "z_plane": np.asarray([[0.0]]),
             "applied_displacement": np.asarray([[float(step_result["applied_displacement"])]]), },
            do_compression=True,
            oned_as="column")
    print("Saved z=0 displacement data for MATLAB to " + displacement_mat_file)

    figures_to_show = []
    if show_plots:
        figures_to_show = [
            solution_figure, stress_figure, peeq_figure]
        if step == 1:
            figures_to_show.insert(0, mesh_figure)

    if figures_to_show:
        # PyCharm's legacy plotting canvas lacks this Matplotlib 3.6 class
        # attribute.  Supplying the standard non-GUI value avoids the
        # deprecation path before displaying every saved figure.
        for figure in figures_to_show:
            canvas_class = type(figure.canvas)
            if not hasattr(canvas_class, "required_interactive_framework"):
                canvas_class.required_interactive_framework = None
        print("Step {}: close the result figures to continue.".format(step))
        plt.show(block=True)
        for figure in figures_to_show:
            plt.close(figure)
    else:
        plt.close("all")


if __name__ == "__main__":
    run_started = time.perf_counter()
    parser = argparse.ArgumentParser(description="Run the original plane-strain NN-FEM model.")
    parser.add_argument("--no-show", action="store_true", help="Save plots without opening blocking windows.")
    parser.add_argument("--output-dir", help="Store figures, results and models in this directory.")
    args = parser.parse_args()
    if args.no_show:
        plt.switch_backend("Agg")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
        print("GPU:", torch.cuda.get_device_name(dev), "| PyTorch:", torch.__version__)

    # Parameters
    YM = 200.0
    PR = 0.2
    sig_y0 = 0.3

    def FlowStressLinear(effective_plastic_strain):
        return sig_y0 + 22.22222 * effective_plastic_strain

    def HardeningModulusLinear(effective_plastic_strain):
        return 22.22222 # YM / 2.0

    # Boundary conditions
    bounding_box = [0.5, 0.5, 1.0]
    # Total prescribed displacement at each step, not displacement increments.
    # Keep the original single-step scales even when later loads are appended.
    # This is a reference unit, NOT a limit on the prescribed displacement.
    displacement_schedule = [0.0, 0.01, 0.0, -0.01]
    normalization_displacement_ref = 0.01

    # Plot mesh
    show_plots = not args.no_show

    # Resolve inputs and outputs relative to this script, independent of the working directory.
    project_directory = os.path.dirname(os.path.abspath(__file__))
    data_directory = os.path.join(project_directory, "data")
    output_root = os.path.abspath(args.output_dir) if args.output_dir else project_directory
    figure_directory = os.path.join(output_root, "figures")
    result_directory = os.path.join(output_root, "save data")
    model_directory = os.path.join(output_root, "save model")
    for output_directory in (figure_directory, result_directory, model_directory):
        os.makedirs(output_directory, exist_ok=True)

    domain = setup_domain(os.path.join(data_directory, "Hole"), bounding_box)
    print("Number of nodes is", domain["nN"])
    print("Number of elements is", domain["nE"])

    mesh_min = torch.min(domain["Nodes"], dim=0)[0]
    mesh_max = torch.max(domain["Nodes"], dim=0)[0]
    expected_min = torch.zeros_like(mesh_min)
    expected_max = domain["Nodes"].new_tensor(bounding_box)
    if (not torch.allclose(mesh_min, expected_min, atol=1.0e-10, rtol=0.0)
        or not torch.allclose(mesh_max, expected_max, atol=1.0e-8, rtol=0.0)):
        raise ValueError("Mesh bounds do not match bounding_box: min=" + str(mesh_min)
                         + ", max=" + str(mesh_max)
                         + ", expected max=" + str(expected_max))
    print("Mesh bounds: min =", mesh_min.numpy(), ", max =", mesh_max.numpy())

    mesh_figure = PlotFEMMesh(domain)
    mesh_output_file = os.path.join(figure_directory, "NNFEM_FEM_Mesh.png")
    mesh_figure.savefig(mesh_output_file, dpi=300, bbox_inches="tight")
    print("Saved finite-element mesh plot to " + mesh_output_file)
    if not show_plots:
        plt.close(mesh_figure)

    # Neural network configuration
    material = {"kinematic": False,
                "flow_stress": FlowStressLinear,
                "hardening_modulus": HardeningModulusLinear,
                "newton_iterations": 1,
                "young_modulus": YM,
                "poisson_ratio": PR,
                "yield_stress": sig_y0,}

    normalization = BuildJ2Normalization(domain, material, reference_displacement=normalization_displacement_ref)

    network = NeuralNet(input_dimension=2, output_dimension=2, hidden_layers=[60, 60, 60, 60, 60], activation='tanh', retrain_seed=seed)
    nn_fem = NNFEMResidualMethod(network, domain, material, normalization)

    print("Actual tensor devices: network =", next(network.parameters()).device, ", nodes =", nn_fem.nodes.device)

    # Optimization configuration
    # Hybrid optimization: Adam supplies the basin-finding stage,
    # then one complete LBFGS call performs local refinement.
    # 'max_iter' below is the actual LBFGS iteration budget inside that single outer call.
    num_epochs_adam = 5000
    num_epochs_lbfgs = 1

    optimizer_adam = optim.Adam(nn_fem.network.parameters(), lr=1.0e-3)
    optimizer_lbfgs = optim.LBFGS(nn_fem.network.parameters(), lr=1.0, max_iter=5000, max_eval=1250,
                                  tolerance_grad=1.0e-8, tolerance_change=1.0e-12, history_size=50,
                                  line_search_fn="strong_wolfe")

    final_result = nn_fem.train_model(displacement_schedule, num_epochs_adam, num_epochs_lbfgs,
                                      optimizer_adam, optimizer_lbfgs, step_callback=OutputLoadStep)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        print("Peak GPU tensor memory (MiB):", torch.cuda.max_memory_allocated(dev) / 2**20)
    print("Main elapsed time including setup and output (s):", time.perf_counter() - run_started)


    # # Replay saved step models to rebuild plastic history, then export this step.
    # step_to_evaluate = 1
    # if not 1 <= step_to_evaluate < len(displacement_schedule):
    #     raise ValueError("step_to_evaluate must be a solved step in displacement_schedule.")
    #
    # model_files = [os.path.join(model_directory, "NNFEM_TrainedModel_Step {}".format(step))
    #                for step in range(1, step_to_evaluate + 1)]
    # for model_file in model_files:
    #     if not os.path.isfile(model_file):
    #         raise FileNotFoundError("History replay requires this step model: " + model_file)
    #
    # def LoadStepModel(step):
    #     nn_fem.network.load_state_dict(torch.load(model_files[step - 1], map_location=dev))
    #
    # def LoadNextStepModel(step_result):
    #     step = int(step_result["step"])
    #     if step < step_to_evaluate:
    #         LoadStepModel(step + 1)
    #
    # LoadStepModel(1)
    # with torch.no_grad():
    #     final_result = nn_fem.train_model(displacement_schedule[:step_to_evaluate + 1], 0, 0,
    #                                       optimizer_adam, optimizer_lbfgs, step_callback=LoadNextStepModel)
    #
    # OutputLoadStep(final_result, save_model=False)
