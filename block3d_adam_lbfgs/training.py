"""Adam/L-BFGS training and complete, atomic checkpoints for diagnostic runs.

An optimizer trial never updates the previous step's material history. Only a
completed step supplies candidate history to the next authorized diagnostic
step. Abaqus references are used exclusively after optimization.
"""
import copy
import csv
from dataclasses import asdict
import hashlib
import os
from pathlib import Path
import platform
import random
import time
import numpy as np
import scipy
import torch
from bbar_fem import State


def mesh_signature(mesh):
    """Hash geometry, connectivity and labels, independent of INP control text."""
    digest = hashlib.sha256()
    for values, dtype in ((mesh.points, '<f8'), (mesh.cells, '<i8'),
                          (mesh.node_labels, '<i8'), (mesh.element_labels, '<i8')):
        digest.update(np.ascontiguousarray(values, dtype=dtype).tobytes())
    return digest.hexdigest()


def config_contract(config, step):
    """Physical/representation settings that must agree across a restart."""
    tc = config['training']
    return {
        'material': copy.deepcopy(config['material']),
        'network': copy.deepcopy(config['network']),
        'patch_bounds_m': list(config['patch_bounds_m']),
        'U_ref_m': config['U_ref_m'],
        'prescribed_u3_m': list(config['prescribed_u3_m'][:step]),
        'training': {key: tc[key] for key in (
            'adam_lr', 'lbfgs_history', 'force_loss_weight', 'moment_loss_weight',
            'relative_free_residual_tolerance', 'relative_force_tolerance',
            'relative_moment_tolerance')},
        'plastic_zone_peeq_threshold': config['plastic_zone_peeq_threshold'],
    }


def cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    return copy.deepcopy(value)


def capture_rng(device=None):
    """Capture CPU RNGs and only the CUDA generator used by this problem.

    CPU runs do not query or initialize otherwise unrelated CUDA devices. The
    older checkpoint ``torch_cuda`` list remains readable by restore_rng.
    """
    device = torch.device('cpu' if device is None else device)
    n = np.random.get_state()
    saved = {'python': random.getstate(),
            'numpy': (n[0], n[1].tolist(), n[2], n[3], n[4]),
            'torch_cpu': torch.get_rng_state(),
            'source_device_type': device.type, 'source_cuda_index': None,
            'cuda_device_count': None, 'active_cuda_state': None, 'torch_cuda': []}
    if device.type == 'cuda':
        index = torch.cuda.current_device() if device.index is None else device.index
        saved.update(source_cuda_index=index, cuda_device_count=torch.cuda.device_count(),
                     active_cuda_state=torch.cuda.get_rng_state(index))
    return saved


def restore_rng(saved, device=None):
    """Restore the source active generator onto the target active device.

    Random-state availability must not prevent a valid mechanical restart on a
    different machine. Cross-device resumes preserve model/optimizer history,
    but do not promise bitwise identical numerical trajectories.
    """
    device = torch.device('cpu' if device is None else device)
    random.setstate(saved['python'])
    n = saved['numpy']
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(saved['torch_cpu'].cpu())
    legacy_states = saved.get('torch_cuda') or []
    cuda_state = saved.get('active_cuda_state')
    source_type = saved.get('source_device_type',
                            'cuda' if cuda_state is not None or legacy_states else 'cpu')
    if device.type != 'cuda':
        if source_type == 'cuda':
            print('RNG notice: restoring on CPU; CUDA RNG skipped. Cross-device results may differ slightly.', flush=True)
        return
    index = torch.cuda.current_device() if device.index is None else device.index
    if cuda_state is None and legacy_states:
        source_index = saved.get('source_cuda_index')
        source_index = 0 if source_index is None else source_index
        if 0 <= source_index < len(legacy_states):
            cuda_state = legacy_states[source_index]
        else:
            cuda_state = legacy_states[0]
            print('RNG notice: saved GPU index is unavailable; using the first stored CUDA generator.', flush=True)
    if cuda_state is None:
        print('RNG notice: checkpoint has no CUDA RNG; keeping the target GPU seed state. '
              'Cross-device continuation is not bitwise reproducible.', flush=True)
        return
    source_count = saved.get('cuda_device_count')
    if source_count is None and legacy_states:
        source_count = len(legacy_states)
    if source_type != 'cuda' or (source_count is not None and source_count != torch.cuda.device_count()):
        print('RNG notice: device configuration changed; mapping the saved active generator to '
              'the target GPU. Bitwise reproducibility is not guaranteed.', flush=True)
    try:
        torch.cuda.set_rng_state(cuda_state.cpu(), device=index)
    except RuntimeError as error:
        # This catch is deliberately limited to setting RNG state, never to a
        # constitutive update, optimizer step or mechanical checkpoint check.
        print('RNG warning: saved CUDA generator is incompatible with this runtime; '
              'keeping the target seed state. Details: ' + str(error), flush=True)


def execution_environment(device):
    """Descriptive runtime metadata; it is not part of the physical contract."""
    device = torch.device(device)
    metadata = dict(python=platform.python_version(), platform=platform.platform(),
        torch=str(torch.__version__), numpy=np.__version__, scipy=scipy.__version__,
        device=str(device), dtype='float64', cpu_threads=torch.get_num_threads(),
        torch_cuda_version=torch.version.cuda, gpu=None, gpu_compute_capability=None)
    if device.type == 'cuda':
        metadata['gpu'] = torch.cuda.get_device_name(device)
        metadata['gpu_compute_capability'] = list(torch.cuda.get_device_capability(device))
    return metadata


def atomic_checkpoint(path, payload):
    """Never replace the last consistent checkpoint until serialization finishes."""
    temporary = path.with_suffix('.pt.tmp')
    torch.save(cpu_tree(payload), temporary)
    os.replace(temporary, path)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda: file.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_provenance(path, root, mode, prior_source=None):
    """Descriptive provenance only; these paths are never restart dependencies."""
    if path is None:
        return dict(source_checkpoint='zero_history', source_checkpoint_sha256='',
                    resume_mode='fresh', inherited_history_source='zero_history')
    path = Path(path).resolve()
    try:
        source = path.relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        source = str(path)
    digest = file_sha256(path)
    # A same-step checkpoint already contains fixed prior history. A next-step
    # checkpoint instead contributes its candidate as the new prior history.
    history_source = (prior_source if prior_source is not None else
                      ('candidate:' + source + '#sha256=' + digest if mode == 'next-step'
                       else 'prior_in_checkpoint:' + source + '#sha256=' + digest))
    return dict(source_checkpoint=source, source_checkpoint_sha256=digest,
                resume_mode=mode, inherited_history_source=history_source)


def _tensor_state(checkpoint, prefix, problem):
    eps = checkpoint[prefix + '_eps_p']
    peeq = checkpoint[prefix + '_peeq']
    expected = (len(problem.mesh.cells), 8)
    if tuple(eps.shape) != expected + (3, 3) or tuple(peeq.shape) != expected:
        raise ValueError(prefix + ' Gauss-point history dimensions differ')
    if not torch.isfinite(eps).all() or not torch.isfinite(peeq).all() or (peeq < 0).any():
        raise ValueError(prefix + ' history is non-finite or has negative PEEQ')
    return State(eps.to(device=problem.device, dtype=torch.float64),
                 peeq.to(device=problem.device, dtype=torch.float64)).committed()


def read_checkpoint(path, problem):
    """Accept complete v2 files and v2 conversions of the historical L-BFGS runs."""
    checkpoint = torch.load(Path(path), map_location='cpu', weights_only=True)
    version = checkpoint.get('checkpoint_version', checkpoint.get('schema_version', 0))
    if version != 2:
        raise ValueError('Use a checkpoint_v2 file; historical files require the verified conversion first')
    if checkpoint.get('mesh_signature') != mesh_signature(problem.mesh):
        raise ValueError('Checkpoint geometry/connectivity/labels do not match this mesh')
    step = int(checkpoint['step'])
    if not 1 <= step <= len(problem.config['prescribed_u3_m']):
        raise ValueError('Checkpoint step is outside the configured loading path')
    expected = config_contract(problem.config, step)
    # Derived contract also validates converted historical fields. No source path
    # or INP filename is used as a substitute for checking actual mesh arrays.
    if config_contract(checkpoint['config'], step) != expected:
        raise ValueError('Checkpoint mechanics, normalization, network or loading prefix differs')
    if 'config_contract' in checkpoint and checkpoint['config_contract'] != expected:
        raise ValueError('Checkpoint contract does not match its configuration')
    if 'normalization' in checkpoint and checkpoint['normalization'] != asdict(problem.norm):
        raise ValueError('Checkpoint normalization differs')
    _tensor_state(checkpoint, 'prior', problem)
    _tensor_state(checkpoint, 'candidate', problem)
    parameters = problem.network.state_dict()
    if set(checkpoint['network']) != set(parameters):
        raise ValueError('Checkpoint network parameters differ')
    for key, value in checkpoint['network'].items():
        if value.shape != parameters[key].shape or not torch.isfinite(value).all():
            raise ValueError('Invalid checkpoint network tensor: ' + key)
    metrics = checkpoint.get('metrics', {})
    aliases = {'adam_completed': 'adam_iterations', 'lbfgs_completed': 'lbfgs_iterations',
               'optimizer_evaluations': 'optimizer_evaluations', 'training_seconds': 'training_seconds'}
    for name, old in aliases.items():
        checkpoint.setdefault(name, metrics.get(old, 0))
    checkpoint['stage'] = checkpoint.get('stage', checkpoint.get('phase', 'lbfgs'))
    if checkpoint['stage'] not in ('adam', 'lbfgs', 'complete'):
        raise ValueError('Invalid checkpoint optimization stage')
    tc = checkpoint['config']['training']
    checkpoint.setdefault('adam_budget', tc.get('adam_iterations', checkpoint['adam_completed']))
    checkpoint.setdefault('lbfgs_budget', tc.get('lbfgs_iterations', checkpoint['lbfgs_completed']))
    checkpoint.setdefault('inherited_history_validated', not checkpoint.get('inherited_unconverged_history',
        metrics.get('inherited_unconverged_history', False)))
    checkpoint.setdefault('legacy_lbfgs_only', 'adam_optimizer' not in checkpoint)
    if checkpoint['legacy_lbfgs_only'] and checkpoint['stage'] == 'adam':
        raise ValueError('Historical checkpoints support L-BFGS continuation only')
    if not np.isfinite(checkpoint.get('loss_scale', np.nan)) or checkpoint['loss_scale'] <= 0:
        raise ValueError('A restart requires the original stage loss_scale; do not recompute it')
    for name in ('adam_completed', 'lbfgs_completed', 'optimizer_evaluations', 'adam_budget', 'lbfgs_budget'):
        if int(checkpoint[name]) != checkpoint[name] or checkpoint[name] < 0:
            raise ValueError('Invalid checkpoint counter: ' + name)
        checkpoint[name] = int(checkpoint[name])
    if checkpoint['adam_completed'] > checkpoint['adam_budget']:
        raise ValueError('Checkpoint Adam count exceeds the recorded schedule')
    if checkpoint['stage'] in ('lbfgs', 'complete'):
        if checkpoint['adam_completed'] != checkpoint['adam_budget']:
            raise ValueError('L-BFGS checkpoint has incomplete Adam history')
        if checkpoint.get('optimizer') is None:
            raise ValueError('L-BFGS optimizer history is missing')
        optimizer = checkpoint['optimizer']
        if len(optimizer['param_groups']) != 1:
            raise ValueError('Expected one L-BFGS parameter group')
        first = optimizer['param_groups'][0]['params'][0]
        state = optimizer['state'].get(first, {})
        if int(state.get('n_iter', 0)) != checkpoint['lbfgs_completed']:
            raise ValueError('Checkpoint L-BFGS n_iter disagrees with the recorded count')
        if int(state.get('func_evals', 0)) + checkpoint['adam_completed'] != checkpoint['optimizer_evaluations']:
            raise ValueError('Checkpoint evaluation count must equal Adam updates plus L-BFGS func_evals')
    elif not all(key in checkpoint for key in ('adam_optimizer', 'scheduler', 'rng_state')):
        raise ValueError('Adam continuation needs optimizer, scheduler and RNG state')
    elif checkpoint['optimizer_evaluations'] != checkpoint['adam_completed']:
        raise ValueError('Adam checkpoint evaluation count differs from completed updates')
    return checkpoint


def _adam(problem, budget):
    optimizer = torch.optim.Adam(problem.network.parameters(), lr=problem.config['training']['adam_lr'])
    # Exactly the experiment schedule, including its zero-budget convention.
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer,
        milestones=sorted(set([int(budget*.5), int(budget*.8)])), gamma=.3)
    return optimizer, scheduler


def _lbfgs(problem):
    return torch.optim.LBFGS(problem.network.parameters(), lr=1., max_iter=50, max_eval=100,
        history_size=problem.config['training']['lbfgs_history'], tolerance_grad=1e-12,
        tolerance_change=1e-15, line_search_fn='strong_wolfe')


def _validate_lbfgs_state(optimizer, completed, evaluations, adam_completed):
    group = optimizer.param_groups[0]
    expected = {'lr': 1., 'history_size': 100, 'tolerance_grad': 1e-12,
                'tolerance_change': 1e-15, 'line_search_fn': 'strong_wolfe'}
    if any(group.get(key) != value for key, value in expected.items()):
        raise ValueError('L-BFGS optimizer settings differ from this experiment')
    state = optimizer.state.get(group['params'][0], {})
    if int(state.get('n_iter', 0)) != completed:
        raise ValueError('L-BFGS internal counter differs from checkpoint iteration count')
    if int(state.get('func_evals', 0)) + adam_completed != evaluations:
        raise ValueError('L-BFGS function evaluations plus Adam updates differ from the saved total')


class StepClock:
    def __init__(self, prior=0.):
        self.prior = float(prior)
        self.start = time.perf_counter()
        self.output_seconds = 0.

    def seconds(self):
        return self.prior + time.perf_counter() - self.start - self.output_seconds

    def output(self, operation):
        before = time.perf_counter()
        try:
            return operation()
        finally:
            self.output_seconds += time.perf_counter() - before


def _row(problem, result, context, clock, label):
    metrics = problem.metrics(result)
    return dict(step=context['step'], stage=label, adam_iterations=context['adam_completed'],
        lbfgs_iterations=context['lbfgs_completed'], optimizer_evaluations=context['optimizer_evaluations'],
        training_seconds=clock.seconds(), strict_converged=metrics['converged'],
        history_validated=bool(context['inherited_history_validated'] and metrics['converged']),
        inherited_unconverged_history=not context['inherited_history_validated'],
        **{key: context[key] for key in ('source_checkpoint', 'source_checkpoint_sha256',
                                        'resume_mode', 'inherited_history_source')}, **metrics)


def _save(problem, result, context, clock, adam, scheduler, lbfgs, path, reason=None):
    metrics = problem.metrics(result)
    payload = dict(checkpoint_version=2, **context,
        phase=context['stage'], target_u3_m=problem.config['prescribed_u3_m'][context['step']-1],
        network=problem.network.state_dict(), config=copy.deepcopy(problem.config),
        mesh_signature=mesh_signature(problem.mesh), mesh_sha256=problem.mesh.sha256,
        config_contract=config_contract(problem.config, context['step']), normalization=asdict(problem.norm),
        prior_eps_p=problem.state.eps_p, prior_peeq=problem.state.peeq,
        candidate_eps_p=result['state'].eps_p, candidate_peeq=result['state'].peeq,
        optimizer=lbfgs.state_dict() if lbfgs is not None else None,
        adam_optimizer=adam.state_dict() if adam is not None else None,
        scheduler=scheduler.state_dict() if scheduler is not None else None,
        rng_state=capture_rng(problem.device), execution_environment=execution_environment(problem.device),
        metrics=metrics, strict_converged=metrics['converged'],
        history_validated=bool(context['inherited_history_validated'] and metrics['converged']),
        inherited_unconverged_history=not context['inherited_history_validated'],
        training_seconds=clock.seconds(), stopping_reason=reason or 'running')
    clock.output(lambda: atomic_checkpoint(path, payload))


def train_step(problem, step, adam_budget, lbfgs_budget, output, checkpoint_every,
               inherited_history_validated=True, resume=None, provenance=None):
    """Finish one diagnostic target. Every saved checkpoint has coherent weights/state."""
    output.mkdir(parents=True, exist_ok=True)
    target = problem.config['prescribed_u3_m'][step-1]
    prior = problem.state.committed()
    context = dict(step=step, stage='adam', adam_completed=0, lbfgs_completed=0,
        optimizer_evaluations=0, adam_budget=adam_budget, lbfgs_budget=lbfgs_budget,
        inherited_history_validated=bool(inherited_history_validated), legacy_lbfgs_only=False)
    context.update(provenance or dict(source_checkpoint='zero_history' if step == 1 else 'in_memory_prior',
        source_checkpoint_sha256='', resume_mode='fresh',
        inherited_history_source='zero_history' if step == 1 else 'in_memory_prior'))
    adam, scheduler = _adam(problem, adam_budget)
    lbfgs = None
    with torch.no_grad():
        result = problem.evaluate(target)
    context['loss_scale'] = 1/max(float(result['loss']), 1e-12)
    clock = StepClock(resume.get('training_seconds', 0.) if resume else 0.)
    if resume:
        for key in ('stage', 'adam_completed', 'lbfgs_completed', 'optimizer_evaluations',
                    'loss_scale', 'inherited_history_validated', 'legacy_lbfgs_only'):
            context[key] = resume[key]
        if context['stage'] == 'complete':
            context['stage'] = 'lbfgs'
        if resume.get('adam_optimizer') is not None:
            adam.load_state_dict(resume['adam_optimizer'])
            scheduler.load_state_dict(resume['scheduler'])
        elif context['stage'] == 'adam':
            raise ValueError('Cannot reconstruct missing historical Adam optimizer state')
        else:
            # Never fabricate Adam history for the old L-BFGS-only checkpoints.
            adam, scheduler = None, None
        if context['stage'] == 'lbfgs':
            lbfgs = _lbfgs(problem)
            lbfgs.load_state_dict(resume['optimizer'])
            _validate_lbfgs_state(lbfgs, context['lbfgs_completed'],
                                  context['optimizer_evaluations'], context['adam_completed'])
        if resume.get('rng_state'):
            restore_rng(resume['rng_state'], problem.device)
    checkpoint_path = output/'candidate_checkpoint.pt'
    log_path = output/'training.csv'
    prior_log = _read_rows(log_path) if resume and log_path.is_file() else []
    # A log can contain updates after the latest consistent checkpoint if a run
    # was interrupted. Retain only history represented by the loaded state.
    prior_log = [row for row in prior_log
                 if int(row.get('adam_iterations') or 0) <= context['adam_completed']
                 and int(row.get('lbfgs_iterations') or 0) <= context['lbfgs_completed']
                 and int(row.get('optimizer_evaluations') or 0) <= context['optimizer_evaluations']]
    with log_path.open('w', newline='', encoding='utf-8') as log_file:
        writer = None

        def record(label):
            nonlocal writer
            def write():
                nonlocal writer
                row = _row(problem, result, context, clock, label)
                if writer is None:
                    writer = csv.DictWriter(log_file, fieldnames=list(row), extrasaction='ignore')
                    writer.writeheader()
                    # Normalize legacy headers to the current diagnostic schema;
                    # obsolete FEM comparison columns are not carried forward.
                    writer.writerows(prior_log)
                writer.writerow(row)
                log_file.flush()
                print('STEP %d %s | Adam %d LBFGS %d | r_free %.6g | force %.6g | P %.6f kN | %.1f s' %
                    (step, label, context['adam_completed'], context['lbfgs_completed'],
                     row['relative_free_residual'], row['relative_force_imbalance'],
                     row['compressive_force_kN'], row['training_seconds']), flush=True)
                return row
            return clock.output(write)

        def save(reason=None):
            _save(problem, result, context, clock, adam, scheduler, lbfgs, checkpoint_path, reason)

        # Save a recoverable state even before the first optimizer call.
        record('resume' if resume else 'initial')
        save()
        last_saved_adam, last_saved_lbfgs = context['adam_completed'], context['lbfgs_completed']
        try:
            if context['stage'] == 'adam':
                for _ in range(context['adam_completed'], adam_budget):
                    adam.zero_grad(set_to_none=True)
                    trial = problem.evaluate(target)
                    context['optimizer_evaluations'] += 1
                    loss = trial['loss']*context['loss_scale']
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Non-finite Adam loss')
                    loss.backward()
                    adam.step()
                    scheduler.step()
                    context['adam_completed'] += 1
                    report = context['adam_completed'] % 500 == 0
                    checkpoint_due = context['adam_completed']-last_saved_adam >= checkpoint_every
                    if report or checkpoint_due:
                        with torch.no_grad():
                            result = problem.evaluate(target)
                        if report:
                            record('adam')
                        if checkpoint_due:
                            save()
                            last_saved_adam = context['adam_completed']
                with torch.no_grad():
                    result = problem.evaluate(target)
                # The experimental optimizer rescales once at the Adam/L-BFGS
                # boundary. Same-step L-BFGS continuation MUST retain this scale.
                context['loss_scale'] = 1/max(float(result['loss']), 1e-12)
                context['stage'] = 'lbfgs'
                lbfgs = _lbfgs(problem)
                record('adam_complete')
                save()
            milestones = sorted(set(v for v in (500, 1000, 2000, 5000, 10000, lbfgs_budget)
                                    if 0 < v <= lbfgs_budget))
            reason = 'iteration_budget'
            first = next(problem.network.parameters())
            while context['lbfgs_completed'] < lbfgs_budget:
                if problem.metrics(result)['converged']:
                    reason = 'strict_equilibrium'
                    break
                next_point = next(v for v in milestones if v > context['lbfgs_completed'])
                batch = min(50, lbfgs_budget-context['lbfgs_completed'], next_point-context['lbfgs_completed'])
                lbfgs.param_groups[0]['max_iter'] = batch
                lbfgs.param_groups[0]['max_eval'] = 2*batch
                previous = lbfgs.state[first].get('n_iter', 0)
                previous_parameters = torch.nn.utils.parameters_to_vector(problem.network.parameters()).detach().clone()

                def closure():
                    lbfgs.zero_grad(set_to_none=True)
                    trial = problem.evaluate(target)
                    context['optimizer_evaluations'] += 1
                    loss = trial['loss']*context['loss_scale']
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Non-finite L-BFGS loss')
                    loss.backward()
                    return loss

                # Strong-Wolfe temporarily changes parameters. No checkpoint is
                # written inside this call or from its exception handler.
                lbfgs.step(closure)
                actual = lbfgs.state[first].get('n_iter', 0)-previous
                context['lbfgs_completed'] += actual
                with torch.no_grad():
                    result = problem.evaluate(target)
                unchanged = torch.equal(previous_parameters,
                    torch.nn.utils.parameters_to_vector(problem.network.parameters()).detach())
                strict = problem.metrics(result)['converged']
                if context['lbfgs_completed'] in milestones or strict or not actual or unchanged or context['lbfgs_completed'] % 250 == 0:
                    record('lbfgs')
                if context['lbfgs_completed']-last_saved_lbfgs >= checkpoint_every:
                    save()
                    last_saved_lbfgs = context['lbfgs_completed']
                if strict:
                    reason = 'strict_equilibrium'
                    break
                if not actual or unchanged:
                    reason = 'optimizer_stalled'
                    break
            if problem.metrics(result)['converged']:
                reason = 'strict_equilibrium'
            if not torch.equal(problem.state.eps_p, prior.eps_p) or not torch.equal(problem.state.peeq, prior.peeq):
                raise RuntimeError('A trial incorrectly mutated the prior plastic history')
            context['stage'] = 'complete'
            final = record('final')
            final['stopping_reason'] = reason
            save(reason)
        except (KeyboardInterrupt, Exception):
            # The last atomic file represents a completed Adam update+scheduler
            # update or a completed entire L-BFGS call. Never save live trial data.
            print('Stopped. Last consistent checkpoint retained: ' + str(checkpoint_path), flush=True)
            raise
    return result, final, context


def _budgets(step, args, defaults):
    default_adam, default_lbfgs = defaults[step]
    return (default_adam if args.adam is None else args.adam,
            default_lbfgs if args.lbfgs is None else args.lbfgs)


SUMMARY_FIELDS = ('step', 'settlement_mm', 'adam_iterations', 'lbfgs_iterations',
    'optimizer_evaluations', 'training_seconds', 'relative_free_residual',
    'relative_force_imbalance', 'relative_moment_imbalance', 'strict_converged',
    'inherited_unconverged_history', 'history_validated', 'stopping_reason',
    'source_checkpoint', 'source_checkpoint_sha256', 'resume_mode',
    'inherited_history_source', 'snapshot', 'Ux_relative_L2', 'Uy_relative_L2',
    'Uz_relative_L2', 'Mises_relative_L2', 'PEEQ_relative_L2',
    'NN_reaction_kN', 'ABAQUS_reaction_kN', 'reaction_absolute_error_kN',
    'reaction_relative_error_percent')


def _write_summary(path, rows):
    """Current-path training diagnostics, five nodal errors and reaction comparison."""
    fields = list(SUMMARY_FIELDS)
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _read_rows(path):
    if not path.is_file():
        return []
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def _prior_rows(output, start, root=None):
    """Retain preceding steps only for an in-place continuation of this path."""
    from field_comparison import REPORT_KEYS, compare_snapshot
    output=Path(output)
    root=Path(__file__).resolve().parent if root is None else Path(root)
    rows = [row for row in _read_rows(output/'summary.csv') if int(row['step']) < start]
    errors = {int(row['step']): row for row in _read_rows(output/'metrics.csv')}
    for row in rows:
        step=int(row['step'])
        for key in REPORT_KEYS:
            if errors.get(step, {}).get(key, '') not in ('', None):
                row[key] = errors[step][key]
        # Older summaries have the five nodal errors but no reaction columns.
        # Recover complete comparisons from that step's actual saved snapshot.
        if any(row.get(key, '') in ('', None) for key in REPORT_KEYS):
            row.update(compare_snapshot(output/('step_%02d'%step)/'final_result.npz',
                                        root/'abaqus'/('abaqus_step_%02d.npz'%step)))
    return rows


def run(problem, args, budgets, root):
    from field_comparison import (export_snapshot, compare_snapshot, plot_comparisons,
                         REPORT_KEYS, write_metrics)
    output = Path(args.out).resolve()
    if output.exists() and not output.is_dir():
        raise NotADirectoryError(str(output))
    resume = None
    inherited = True
    provenance = checkpoint_provenance(None, root, 'fresh')
    start, stop = 1, args.through
    if args.command == 'resume':
        if output.exists() and Path(args.checkpoint).resolve().parent.parent != output:
            raise ValueError('To resume into an existing result directory, use a checkpoint from that '
                             'same directory; otherwise set OUTPUT_DIRECTORY to a new directory.')
        resume = read_checkpoint(args.checkpoint, problem)
        if args.mode == 'same-step':
            start = stop = resume['step']
            adam_budget = resume['adam_budget']
            if args.adam is not None and args.adam != adam_budget:
                raise ValueError('Same-step continuation cannot change the Adam budget or scheduler plan')
            lbfgs_budget = resume['lbfgs_budget'] if args.lbfgs is None else args.lbfgs
            if lbfgs_budget < resume['lbfgs_completed']:
                raise ValueError('RESUME_LBFGS_TOTAL is a cumulative budget and cannot be below completed iterations')
            inherited = bool(resume['inherited_history_validated'])
            problem.state = _tensor_state(resume, 'prior', problem)
            prior_source = resume.get('inherited_history_source')
            if prior_source is None and resume['step'] == 1:
                prior_source = 'zero_history'
            provenance = checkpoint_provenance(args.checkpoint, root, 'same-step', prior_source)
        else:
            start = resume['step']+1
            stop = start if args.through is None else args.through
            if stop < start or stop > len(problem.config['prescribed_u3_m']):
                raise ValueError('No configured next steps in the requested range')
            # Explicit next-step authorization may use an unconverged candidate;
            # inherited-history flags remain false thereafter.
            inherited = bool(resume.get('history_validated', False))
            problem.state = _tensor_state(resume, 'candidate', problem)
            provenance = checkpoint_provenance(args.checkpoint, root, 'next-step')
        problem.network.load_state_dict(resume['network'])
    if stop is None or not 1 <= start <= stop <= len(problem.config['prescribed_u3_m']):
        raise ValueError('Invalid loading-step range')
    # References never enter optimization; check all inputs before replacing reports.
    for step in range(start, stop+1):
        reference = Path(root)/'abaqus'/('abaqus_step_%02d.npz' % step)
        if not reference.is_file():
            raise FileNotFoundError('Missing plotting reference: ' + str(reference))
    output.mkdir(parents=True, exist_ok=True)
    rows = _prior_rows(output, start, root) if args.command == 'resume' else []
    def write_reports():
        _write_summary(output/'summary.csv', rows)
        metric_rows = [dict(step=int(row['step']), **{key: row[key] for key in REPORT_KEYS})
                       for row in rows if all(row.get(key, '') not in ('', None) for key in REPORT_KEYS)]
        write_metrics(output/'metrics.csv', metric_rows)
    write_reports()
    for old_step in sorted(output.glob('step_*')):
        suffix = old_step.name[5:]
        if old_step.is_dir() and suffix.isdigit() and int(suffix) > stop:
            print('Existing %s is not updated by this run and is excluded from the active tables. '
                  'Its old history must not be used as the continuation of newly computed steps.' %
                  old_step.name, flush=True)
    try:
        for step in range(start, stop+1):
            same_step = args.command == 'resume' and args.mode == 'same-step'
            if not same_step:
                adam_budget, lbfgs_budget = _budgets(step, args, budgets)
            print('Step %d: Adam total %d, L-BFGS total %d; inherited history validated: %s' %
                  (step, adam_budget, lbfgs_budget, inherited), flush=True)
            step_dir = output/('step_%02d' % step)
            result, row, context = train_step(problem, step, adam_budget, lbfgs_budget, step_dir,
                args.checkpoint_every, inherited, resume if same_step else None, provenance)
            metrics = problem.metrics(result)
            metadata = dict(strict_converged=row['strict_converged'], history_validated=row['history_validated'],
                inherited_unconverged_history=row['inherited_unconverged_history'],
                step=step, prescribed_u3_m=problem.config['prescribed_u3_m'][step-1],
                adam_iterations=context['adam_completed'], lbfgs_iterations=context['lbfgs_completed'],
                optimizer_evaluations=context['optimizer_evaluations'], training_seconds=row['training_seconds'])
            snapshot = step_dir/'final_result.npz'
            export_snapshot(problem, result, metrics, snapshot, metadata=metadata)
            reference = Path(root)/'abaqus'/('abaqus_step_%02d.npz' % step)
            row.update(compare_snapshot(snapshot, reference))
            row['settlement_mm'] = -problem.config['prescribed_u3_m'][step-1]*1000
            row['snapshot'] = str(snapshot.relative_to(output))
            rows.append(row)
            write_reports()
            plot_comparisons(snapshot, reference, step_dir, step=step)
            if step < stop:
                problem.state = result['state'].committed()
                inherited = row['history_validated']
                provenance = checkpoint_provenance(step_dir/'candidate_checkpoint.pt', root, 'next-step')
        return 0
    except KeyboardInterrupt:
        print('Interrupted. Resume the latest candidate_checkpoint.pt in this result directory '
              "with RUN_MODE = 'resume_same_step', or choose a new OUTPUT_DIRECTORY.", flush=True)
        return 130
