"""3D NN-FEM indentation with Adam and L-BFGS only.

Edit the settings below, then run this file directly in PyCharm. Units: m, kN, kPa.
The mechanical core is identical to the validated production implementation.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import copy
import csv
from dataclasses import dataclass, asdict
from pathlib import Path
import platform
import random
import sys
import time
from types import SimpleNamespace
import numpy as np
import torch
from bbar_fem import (Material, State, Prep_B_physical_Hex, FE_Internal_Force_Gauss,
                    AssembleElasticStiffnessHex, ElasticStiffnessPreconditioner)
from displacement_network import NeuralNet, hard_displacement, symmetric_fourier_coordinates, block_lifting
from abaqus_mesh import read_hex8, structured_mesh, block_constraints

ROOT = Path(__file__).resolve().parent

# 在 PyCharm 中直接运行本文件；只需修改下面的配置，不使用命令行参数。
# train：从头重算；plot：只重新绘图；其余两项用于同一步续算或接着下一步。
RUN_MODE = 'train'  # 'train', 'plot', 'resume_same_step', 'resume_next_step'
TRAIN_THROUGH_STEP = 4  # 从头训练到第几步；改成 5 即从 Step 1 一直重算到 Step 5。
PLOT_STEPS = (1, 2, 3, 4, 5)  # plot 模式重新处理的已保存步骤。
RESUME_CHECKPOINT = 'results/step_04/candidate_checkpoint.pt'
RESUME_THROUGH_STEP = 5  # resume_next_step 模式的最后一步。
RESUME_LBFGS_TOTAL = 100000  # resume_same_step 模式的累计 L-BFGS 上限，不是新增次数。
DEVICE = 'auto'  # 'auto' 自动选 GPU/CPU；也可指定 'cuda' 或 'cpu'。
OUTPUT_DIRECTORY = 'results'  # 所有相对路径均以本文件所在目录为基准。
CPU_THREADS = min(4, os.cpu_count() or 1)
CHECKPOINT_EVERY = 250
PLOT_DPI = 300

# (Adam updates, L-BFGS internal iterations), cumulative within each load step.
# 新加载步按下表执行；同一步续算仅使用 RESUME_LBFGS_TOTAL 延长原有优化。
STEP_BUDGETS = {1: (5000, 10000), 2: (5000, 10000), 3: (5000, 10000),
                4: (5000, 20000), 5: (5000, 100000)}
DEFAULT_CONFIG = {
    'mesh_file': 'data/block3d_1p75.inp',
    'patch_bounds_m': [1.5, 2.5, 1.5, 2.5, 5.0],
    'material': {'E_kPa': 1.0e7, 'nu': 0.48, 'yield_kPa': 848.7, 'H_kPa': 0.0},
    'prescribed_u3_m': [-0.00015, -0.00025, -0.00065, -0.0011, -0.00175],
    'U_ref_m': 0.002,
    'network': {'hidden_layers': [96, 96, 96], 'seed': 1234,
        'representation': 'symmetric_fourier', 'frequencies': [1.0, 2.0, 4.0, 6.0],
        'output_scale': 0.1},
    'training': {'adam_lr': 0.001, 'lbfgs_history': 100, 'cpu_threads': 4,
        'force_loss_weight': 1.0, 'moment_loss_weight': 1.0,
        'relative_free_residual_tolerance': 1.0e-3,
        'relative_force_tolerance': 1.0e-3,
        'relative_moment_tolerance': 1.0e-3},
    'plastic_zone_peeq_threshold': 1.0e-6,
}


@dataclass(frozen=True)
class Normalization:
    L_ref_m: float
    U_ref_m: float
    strain_ref: float
    stress_ref_kPa: float
    force_ref_kN: float
    moment_ref_kNm: float

    @classmethod
    def build(cls, points, E, U_ref):
        L = float(np.ptp(points, axis=0).max())
        if L <= 0 or U_ref <= 0:
            raise ValueError("Positive length and displacement reference required")
        strain = U_ref/L
        stress = E*strain
        return cls(L, U_ref, strain, stress, stress*L**2, stress*L**3)


def reaction_balance(residual, constrained, positions_bar, external=None, center=None):
    """Mask by COMPONENT before both the sum and the cross product.

    R = (f_int-f_ext)_c. A fixed node's free tangential residual is NOT a reaction.
    Total external force is added separately, if present (zero in this case).
    """
    reaction = torch.where(constrained, residual, torch.zeros_like(residual))
    loads = reaction if external is None else reaction + external
    center = positions_bar.mean(0) if center is None else center
    arms = positions_bar-center
    return reaction, loads.sum(0), torch.linalg.cross(arms, loads, dim=-1).sum(0)


class NNFEMResidualMethod:
    def __init__(self, mesh, config, device='cpu'):
        self.mesh, self.config = mesh, config
        self.device = torch.device(device)
        self.tensor = lambda x: torch.as_tensor(x, dtype=torch.float64, device=self.device)
        physical = config['material']
        self.norm = Normalization.build(mesh.points, physical['E_kPa'], config['U_ref_m'])
        self.material = Material(1., physical['nu'], physical['yield_kPa']/self.norm.stress_ref_kPa,
                                 physical.get('H_kPa', 0.)/physical['E_kPa'])
        pmin = mesh.points.min(0)
        self.positions = self.tensor((mesh.points-pmin)/self.norm.L_ref_m)
        self.center = (self.positions.amin(0)+self.positions.amax(0))/2
        self.unit_coordinates = self.tensor((mesh.points-pmin)/np.ptp(mesh.points, axis=0))
        self.conn = torch.as_tensor(mesh.cells, dtype=torch.long, device=self.device)
        mask, patch = block_constraints(mesh, config['patch_bounds_m'])
        self.constrained = torch.as_tensor(mask, device=self.device)
        self.free = ~self.constrained
        self.patch = torch.as_tensor(patch, device=self.device)
        self.external = torch.zeros_like(self.positions)
        self.quad = Prep_B_physical_Hex(self.positions, self.conn)
        self.state = State.zeros(len(mesh.cells), self.positions)
        network_config = dict(config['network'])
        self.representation = network_config.pop('representation', 'plain')
        frequencies = network_config.pop('frequencies', [1.,2.,4.,6.])
        self.network_output_scale = network_config.pop('output_scale', .1)
        if self.representation == 'symmetric_fourier':
            self.features, self.inverse, self.parity = symmetric_fourier_coordinates(self.unit_coordinates, frequencies)
            span = np.ptp(mesh.points, axis=0)
            x0,x1,y0,y1,_ = config['patch_bounds_m']
            self.lifting,self.factors = block_lifting(self.unit_coordinates,
                [(x0-pmin[0])/span[0],(x1-pmin[0])/span[0],(y0-pmin[1])/span[1],(y1-pmin[1])/span[1]])
            network_config['input_dimension'] = self.features.shape[1]
        elif self.representation != 'plain':
            raise ValueError('Unknown network representation')
        self.network = NeuralNet(**network_config).to(device=self.device, dtype=torch.float64)
        before = time.perf_counter()
        self.stiffness = AssembleElasticStiffnessHex(len(mesh.points), self.conn, self.quad, 1., self.material.nu)
        self.preconditioner = ElasticStiffnessPreconditioner(self.stiffness, self.free)
        self.setup_seconds = time.perf_counter()-before

    def getUP(self, prescribed_m):
        if self.representation == 'symmetric_fourier':
            return self.displacement_from_raw(self.network(self.features), prescribed_m)
        raw = self.network(2*self.unit_coordinates-1)
        return hard_displacement(raw, self.unit_coordinates, self.constrained, self.patch,
                                 prescribed_m/self.norm.U_ref_m)

    def displacement_from_raw(self, raw, prescribed_m):
        """All free displacements remain decoded from MLP weights only."""
        raw = raw[self.inverse]*self.parity
        u = self.network_output_scale*raw*self.factors
        prescribed = prescribed_m/self.norm.U_ref_m
        u = torch.stack([u[:,0],u[:,1],u[:,2]+prescribed*self.lifting],-1)
        u = torch.where(self.constrained,torch.zeros_like(u),u)
        return torch.stack([u[:,0],u[:,1],torch.where(self.patch,prescribed,u[:,2])],-1)

    def evaluate(self, prescribed_m):
        u = self.getUP(prescribed_m)
        fint, strain, stress, trial = FE_Internal_Force_Gauss(u, self.conn, self.quad, self.state, self.material)
        residual = fint-self.external
        free_residual = residual[self.free]
        reaction, force, moment = reaction_balance(residual, self.constrained, self.positions,
                                                   self.external, self.center)
        leq = self.preconditioner.quadratic_loss(free_residual)
        lf, lm = .5*force.square().sum(), .5*moment.square().sum()
        tc = self.config['training']
        loss = leq + tc['force_loss_weight']*lf + tc['moment_loss_weight']*lm
        return dict(loss=loss, loss_free=leq, loss_force=lf, loss_moment=lm,
                    u=u, strain=strain, stress=stress, state=trial, residual=free_residual,
                    reaction=reaction, balance_force=force, balance_moment=moment)

    @torch.no_grad()
    def metrics(self, result):
        norm = self.norm
        R = result['reaction']
        rf = result['residual']
        f, m = result['balance_force'], result['balance_moment']
        load_norm = max(float(torch.linalg.vector_norm(R)), 1e-12)
        top = -float(R[self.patch,2].sum())
        force_scale = max(abs(top), float(torch.linalg.vector_norm(self.external)), 1e-12)
        # At a zero-load/unloaded state use reaction norm when top resultant vanishes.
        force_scale = max(force_scale, load_norm)
        result_metrics = {k: float(result[k]) for k in ('loss','loss_free','loss_force','loss_moment')}
        result_metrics.update(relative_free_residual=float(torch.linalg.vector_norm(rf))/load_norm,
                              relative_force_imbalance=float(torch.linalg.vector_norm(f))/force_scale,
                              relative_moment_imbalance=float(torch.linalg.vector_norm(m))/force_scale,
                              free_residual_l2_kN=float(torch.linalg.vector_norm(rf))*norm.force_ref_kN,
                              free_residual_max_kN=float(rf.abs().max())*norm.force_ref_kN,
                              compressive_force_kN=top*norm.force_ref_kN,
                              max_PEEQ=float(result['state'].peeq.max())*norm.strain_ref)
        area = (self.config['patch_bounds_m'][1]-self.config['patch_bounds_m'][0]) * (
                self.config['patch_bounds_m'][3]-self.config['patch_bounds_m'][2])
        result_metrics['mean_pressure_kPa'] = result_metrics['compressive_force_kN']/area
        for i, axis in enumerate('xyz'):
            result_metrics[f'force_balance_{axis}_kN'] = float(f[i])*norm.force_ref_kN
            result_metrics[f'moment_balance_{axis}_kNm'] = float(m[i])*norm.moment_ref_kNm
        tc = self.config['training']
        result_metrics['converged'] = bool(
            np.isfinite(list(result_metrics.values())).all()
            and result_metrics['relative_free_residual'] <= tc['relative_free_residual_tolerance']
            and result_metrics['relative_force_imbalance'] <= tc['relative_force_tolerance']
            and result_metrics['relative_moment_imbalance'] <= tc['relative_moment_tolerance'])
        return result_metrics

    def summary(self):
        return dict(nodes=len(self.mesh.points), elements=len(self.mesh.cells),
                    gauss_points=8*len(self.mesh.cells), patch_nodes=int(self.patch.sum()),
                    free_dofs=int(self.free.sum()), constrained_dofs=int(self.constrained.sum()),
                    normalization=asdict(self.norm), mesh_sha256=self.mesh.sha256,
                    device=str(self.device), K0_setup_seconds=self.setup_seconds,
                    Kff_nonzeros=self.preconditioner.matrix.nnz,
                    LU_nonzeros=self.preconditioner.factor.L.nnz+self.preconditioner.factor.U.nnz,
                    python=platform.python_version(), torch=str(torch.__version__),
                    python_executable=sys.executable, python_prefix=sys.prefix,
                    torch_package_path=str(Path(torch.__file__).resolve()),
                    gpu=torch.cuda.get_device_name() if self.device.type=='cuda' else None)

    @torch.no_grad()
    def elastic_reference_check(self):
        """Independent small-load FE solve; never used as a trained NN solution.

        This checks physical force scales and compares the initial elastic slope
        against the supplied Abaqus curve. It does not initialize the network.
        """
        u = torch.zeros_like(self.positions)
        displacement_m = -1e-6
        u[self.patch, 2] = displacement_m/self.norm.U_ref_m
        rhs = -self.stiffness @ u.cpu().numpy().reshape(-1)
        u[self.free] = self.preconditioner.solve(self.tensor(rhs[self.free.cpu().numpy().reshape(-1)]))
        zero = State.zeros(len(self.conn), self.positions)
        f, _, _, trial = FE_Internal_Force_Gauss(u, self.conn, self.quad, zero, self.material)
        force = -float(f[self.patch,2].sum())*self.norm.force_ref_kN
        free_norm = float(torch.linalg.vector_norm(f[self.free]))*self.norm.force_ref_kN
        report = dict(settlement_m=-displacement_m, compressive_force_kN=force,
                      free_residual_l2_kN=free_norm, max_PEEQ=float(trial.peeq.max())*self.norm.strain_ref,
                      description='Direct elastic FE check; not a trained neural-network result')
        reference = ROOT/'data'/'abaqus_reference_curve.csv'
        if reference.exists():
            with reference.open(newline='', encoding='utf-8-sig') as file:
                for row in csv.DictReader(file):
                    if float(row['settlement_m'])>0 and float(row['max_PEEQ'])==0:
                        slope = float(row['compressive_force_kN'])/float(row['settlement_m'])
                        report['Abaqus_initial_slope_kN_per_m'] = slope
                        report['relative_initial_slope_difference'] = abs(force/(-displacement_m)/slope-1)
                        break
        return report


def validate_config(config):
    targets = np.asarray(config['prescribed_u3_m'], dtype=float)
    if targets.ndim != 1 or not len(targets) or not np.isfinite(targets).all():
        raise ValueError("prescribed_u3_m must contain finite absolute displacements")
    m = config['material']
    Material(m['E_kPa'], m['nu'], m['yield_kPa'], m.get('H_kPa', 0.))
    if not np.isfinite(config['U_ref_m']) or config['U_ref_m'] <= 0:
        raise ValueError("U_ref_m must be fixed and positive")
    n, t = config['network'], config['training']
    if n.get('representation') not in ('plain', 'symmetric_fourier'):
        raise ValueError("Unknown neural representation")
    if n.get('output_scale', .1) <= 0:
        raise ValueError("network output_scale must be positive")
    for key in ('force_loss_weight', 'moment_loss_weight'):
        if not np.isfinite(t[key]) or t[key] < 0:
            raise ValueError(key + " must be finite and nonnegative")
    for key in ('relative_free_residual_tolerance', 'relative_force_tolerance',
                'relative_moment_tolerance', 'adam_lr'):
        if not np.isfinite(t[key]) or t[key] <= 0:
            raise ValueError(key + " must be finite and positive")
    if t['lbfgs_history'] != 100:
        raise ValueError("This experiment uses L-BFGS history_size=100")


def project_path(value):
    path = Path(value)
    return (path if path.is_absolute() else ROOT/path).resolve()


def configured_run():
    """Adapt editable top-level settings to the existing training implementation."""
    if RUN_MODE not in ('train', 'plot', 'resume_same_step', 'resume_next_step'):
        raise ValueError('RUN_MODE must be train, plot, resume_same_step, or resume_next_step')
    args = SimpleNamespace(out=project_path(OUTPUT_DIRECTORY), device=DEVICE,
        cpu_threads=CPU_THREADS, checkpoint_every=CHECKPOINT_EVERY,
        adam=None, lbfgs=None, checkpoint=None, mode=None)
    if RUN_MODE == 'train':
        args.command, args.through = 'train', TRAIN_THROUGH_STEP
    elif RUN_MODE == 'plot':
        args.command, args.through = 'plot', None
    else:
        args.command = 'resume'
        args.checkpoint = project_path(RESUME_CHECKPOINT)
        if RUN_MODE == 'resume_same_step':
            args.mode, args.through = 'same-step', None
            args.lbfgs = RESUME_LBFGS_TOTAL
        else:
            args.mode, args.through = 'next-step', RESUME_THROUGH_STEP
    return args


def resolve_device(requested):
    """Select a supported backend without changing model precision or physics."""
    if requested == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    if requested == 'cuda' and not torch.cuda.is_available():
        raise ValueError("CUDA/ROCm is unavailable. Check the PyTorch build/driver, or set DEVICE = 'cpu'.")
    if requested not in ('cpu', 'cuda'):
        raise ValueError('Unsupported device: ' + requested)
    return requested


def main():
    args = configured_run()
    if args.command == 'plot':
        from field_comparison import generate_saved_results
        return generate_saved_results(args.out, PLOT_STEPS, dpi=PLOT_DPI)
    from training import run
    if args.out.exists() and not args.out.is_dir():
        raise ValueError('OUTPUT_DIRECTORY is not a directory: ' + str(args.out))
    if any(not isinstance(value, int) or isinstance(value, bool) or value < 1
           for value in (args.cpu_threads, args.checkpoint_every)):
        raise ValueError('CPU_THREADS and CHECKPOINT_EVERY must be positive integers')
    if args.lbfgs is not None and (not isinstance(args.lbfgs, int)
                                 or isinstance(args.lbfgs, bool) or args.lbfgs < 0):
        raise ValueError('RESUME_LBFGS_TOTAL must be a nonnegative integer')
    config = copy.deepcopy(DEFAULT_CONFIG)
    config['training']['cpu_threads'] = args.cpu_threads
    validate_config(config)
    if args.through is not None and (not isinstance(args.through, int)
            or isinstance(args.through, bool) or not 1 <= args.through <= len(config['prescribed_u3_m'])):
        raise ValueError('TRAIN_THROUGH_STEP / RESUME_THROUGH_STEP is outside the configured loading path')
    for step, budget in STEP_BUDGETS.items():
        if len(budget) != 2 or any(not isinstance(value, int) or isinstance(value, bool)
                                  or value < 0 for value in budget):
            raise ValueError('STEP_BUDGETS[%s] must contain nonnegative integer Adam/L-BFGS counts' % step)
    if args.command == 'resume' and not args.checkpoint.is_file():
        raise FileNotFoundError('RESUME_CHECKPOINT does not exist: ' + str(args.checkpoint))
    requested_device = args.device
    args.device = resolve_device(requested_device)
    print('Device: %s -> %s; CPU threads: %d' % (requested_device, args.device, args.cpu_threads), flush=True)
    if requested_device == 'auto' and args.device == 'cpu':
        print('No CUDA/ROCm GPU is available to this PyTorch environment; using CPU.', flush=True)
    torch.set_num_threads(args.cpu_threads)
    torch.set_default_dtype(torch.float64)
    random.seed(config['network']['seed'])
    np.random.seed(config['network']['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    problem = NNFEMResidualMethod(read_hex8(ROOT/config['mesh_file']), config, args.device)
    print('Model:', problem.summary(), flush=True)
    print('Adam + L-BFGS only; comparison is postprocessing, not a loss term.', flush=True)
    return run(problem, args, STEP_BUDGETS, ROOT)


if __name__ == '__main__':
    main()
