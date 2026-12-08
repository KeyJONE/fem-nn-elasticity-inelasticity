"""Save snapshots, five full-node L2 errors, reactions, and two PNGs per step.

L2 = norm(NFEM_EP_raw - FEM_raw) / norm(FEM_raw), over ALL full-model nodes.
There are no volume weights, free-DOF masks, or display clipping in this norm.
Stored L2 values are ratios; multiply by 100 for percent. No solver or torch
is imported here. Rendering dependencies are loaded only when plots are made.
Reactions are top-patch vertical totals in kN, compression positive. Reaction
relative error is an absolute percentage, unlike the ratio-valued L2 columns.
"""
from pathlib import Path
import csv
import json
import os

import numpy as np

ROOT = Path(__file__).resolve().parent
FIELDS = ('Ux','Uy','Uz','Mises','PEEQ')
METRIC_KEYS = tuple(field+'_relative_L2' for field in FIELDS)
REACTION_KEYS = ('NN_reaction_kN','ABAQUS_reaction_kN',
                 'reaction_absolute_error_kN','reaction_relative_error_percent')
REPORT_KEYS = METRIC_KEYS + REACTION_KEYS
HEX_SIGNS = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                      [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],dtype=float)


def array(value):
    """Accept a NumPy array or a tensor without importing torch."""
    return value.detach().cpu().numpy() if hasattr(value,'detach') else np.asarray(value)


def export_snapshot(problem, result, metrics, path, metadata=None):
    """Save physical fields and self-contained postprocessing metadata.

    This is called by the trainer with already evaluated tensors; it does not
    solve or change material histories. A snapshot is NOT a training restart:
    use candidate_checkpoint.pt for network/optimizer/material-history restart.
    """
    norm = problem.norm
    points = np.asarray(problem.mesh.points)
    cells = np.asarray(problem.mesh.cells)
    u = array(result['u']) * norm.U_ref_m
    patch = array(problem.patch).astype(bool)
    data = dict(
        schema_version=np.array(1),
        coordinates_m=points, connectivity=cells,
        node_labels=problem.mesh.node_labels, element_labels=problem.mesh.element_labels,
        connectivity_node_labels=problem.mesh.node_labels[cells],
        displacement_m=u,
        PEEQ_GP=array(result['state'].peeq) * norm.strain_ref,
        stress_GP_kPa=array(result['stress']) * norm.stress_ref_kPa,
        plastic_strain_GP=array(result['state'].eps_p) * norm.strain_ref,
        constrained_reactions_kN=array(result['reaction']) * norm.force_ref_kN,
        constrained_mask=array(problem.constrained).astype(bool),
        free_mask=array(problem.free).astype(bool), patch_mask=patch,
        patch_bounds_m=np.asarray(problem.config['patch_bounds_m']),
        element_volumes_m3=array(problem.quad.weight.sum(1)) * norm.L_ref_m**3,
        settlement_m=np.array(-float(u[patch, 2].mean())),
        compressive_force_kN=np.array(metrics['compressive_force_kN']),
        plastic_zone_peeq_threshold=np.array(problem.config['plastic_zone_peeq_threshold']),
        strict_converged=np.array(metrics['converged']),
        normalization_json=np.array(json.dumps(vars(norm), sort_keys=True)),
        metrics_json=np.array(json.dumps(metrics, sort_keys=True)),
        stress_component_labels=np.array(['11','22','33','12','13','23']),
        stress_storage=np.array('Symmetric 3x3 tensor at each integration point'),
        integration_point_natural_coordinates=HEX_SIGNS / np.sqrt(3.),
        ordering=np.array('Node/element axes follow saved labels; connectivity is zero based. GP order: Hex8 corner sign order / sqrt(3).'),
    )
    if 'residual' in result:
        data['free_residual_components_kN'] = array(result['residual']) * norm.force_ref_kN
    for key in ('relative_free_residual', 'relative_force_imbalance', 'relative_moment_imbalance'):
        data[key] = np.array(metrics[key])
    if metadata:
        for key, value in metadata.items():
            if key in data and key != 'strict_converged':
                raise ValueError('Metadata must not override physical field: ' + key)
            if isinstance(value, (dict, list, tuple)):
                data[key + '_json'] = np.array(json.dumps(value, sort_keys=True))
            elif value is not None:
                data[key] = np.array(value)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.npz.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **data)
    os.replace(temporary, destination)
    return destination

def metrics_from_fields(data):
    """Five unweighted relative L2 norms using full-domain RAW nodal fields."""
    prediction=np.asarray(data['fields_nn_raw'],dtype=float)
    reference=np.asarray(data['fields_abaqus_raw'],dtype=float)
    if prediction.ndim!=2 or prediction.shape[1]!=5 or reference.shape!=prediction.shape:
        raise ValueError('Expected matching full-node arrays with five fields')
    if not np.isfinite(prediction).all() or not np.isfinite(reference).all():
        raise ValueError('L2 inputs must be finite')
    numerator=np.linalg.norm(prediction-reference,axis=0)
    denominator=np.linalg.norm(reference,axis=0)
    return {key:(float(n/d) if d else (0. if n==0 else float('inf')))
            for key,n,d in zip(METRIC_KEYS,numerator,denominator)}


def _reaction_metrics(nn, reference):
    """Align full-mesh labels and sum ONLY vertical reactions on the top patch."""
    labels=np.asarray(nn['node_labels'])
    ref_labels=np.asarray(reference['node_labels'])
    if (labels.ndim!=1 or ref_labels.ndim!=1 or len(labels)!=len(ref_labels)
            or len(np.unique(labels))!=len(labels)
            or len(np.unique(ref_labels))!=len(ref_labels)
            or not np.array_equal(np.sort(labels),np.sort(ref_labels))):
        raise ValueError('Reaction comparison requires identical unique node label sets')
    ref_order=np.argsort(ref_labels)
    ref_rows=ref_order[np.searchsorted(ref_labels[ref_order],labels)]
    patch_labels=np.asarray(reference['patch_node_labels'])
    if (patch_labels.ndim!=1 or len(patch_labels)==0
            or len(np.unique(patch_labels))!=len(patch_labels)
            or not np.all(np.isin(patch_labels,labels))):
        raise ValueError('Reference loading patch contains invalid or duplicate labels')
    expected_patch=np.isin(labels,patch_labels)
    # Historical NN snapshots lack patch_mask; reference labels define exactly
    # the same full loading patch without relying on array storage order.
    patch=np.asarray(nn.get('patch_mask',expected_patch),dtype=bool)
    if patch.shape!=labels.shape or not np.array_equal(patch,expected_patch):
        raise ValueError('Snapshot patch_mask differs from matched ABAQUS patch labels')
    for name,source,rows in (('NN',nn,np.arange(len(labels))),
                             ('ABAQUS',reference,ref_rows)):
        coordinates=np.asarray(source['coordinates_m'],dtype=float)[rows]
        if coordinates.shape!=(len(labels),3) or not np.isfinite(coordinates).all():
            raise ValueError(name+' reaction coordinates must be finite N x 3')
        tolerance=1e-10*max(1.,float(np.ptp(coordinates,axis=0).max()))
        if not np.all(np.isclose(coordinates[patch,2],coordinates[:,2].max(),
                                rtol=0,atol=tolerance)):
            raise ValueError(name+' reaction patch is not on the top surface')
    reaction_nn=np.asarray(nn['constrained_reactions_kN'],dtype=float)
    reaction_ref=np.asarray(reference['RF_kN'],dtype=float)
    for name,values in (('NN',reaction_nn),('ABAQUS',reaction_ref)):
        if values.shape!=(len(labels),3) or not np.isfinite(values).all():
            raise ValueError(name+' reaction field must be finite N x 3 in kN')
    force_nn=-float(np.sum(reaction_nn[patch,2],dtype=np.float64))
    force_ref=-float(np.sum(reaction_ref[ref_rows][patch,2],dtype=np.float64))
    for name,source,force in (('NN',nn,force_nn),('ABAQUS',reference,force_ref)):
        if 'compressive_force_kN' in source:
            saved=float(np.asarray(source['compressive_force_kN']).item())
            if not np.isfinite(saved):
                raise ValueError(name+' saved compressive force is nonfinite')
            np.testing.assert_allclose(force,saved,rtol=1e-10,atol=1e-9,
                                       err_msg=name+' stored force differs from top-patch reaction sum')
    absolute=abs(force_nn-force_ref)
    relative=100.*absolute/abs(force_ref) if force_ref else (0. if absolute==0. else float('inf'))
    return dict(zip(REACTION_KEYS,(force_nn,force_ref,absolute,relative)))


def reaction_metrics(snapshot_path, reference_path):
    """NN/FEM patch reactions, absolute kN error, and absolute percent error."""
    from nodal_recovery import load_npz
    return _reaction_metrics(load_npz(snapshot_path),load_npz(reference_path))


def compare_snapshot(snapshot_path, reference_path):
    """Five full-node relative L2 errors plus the four reaction report fields."""
    from nodal_recovery import recover_snapshot
    report=metrics_from_fields(recover_snapshot(snapshot_path,reference_path))
    report.update(reaction_metrics(snapshot_path,reference_path))
    return report


def plot_comparisons(snapshot_path, reference_path, output_dir, step=None, dpi=300):
    """Write result_comparison.png and absolute_error.png in output_dir."""
    from nodal_recovery import recover_snapshot
    from plot_fields import render_comparisons
    data=recover_snapshot(snapshot_path,reference_path)
    actual_step=int(data['metadata']['step'])
    if step is not None and int(step)!=actual_step:
        raise ValueError('Requested plot step differs from snapshot/reference step')
    return render_comparisons(data,output_dir,actual_step,dpi=dpi)


def write_metrics(path, rows):
    """Atomically save step, five ratio-valued L2 errors, and reaction fields."""
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.csv.tmp')
    columns=['step',*REPORT_KEYS]
    with temporary.open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns)
        writer.writeheader()
        writer.writerows({key:row[key] for key in columns} for row in rows)
    os.replace(temporary,path)


def generate_saved_results(results, steps, output=None, dpi=300, metrics_only=False):
    """Postprocess selected saved steps; called by main's RUN_MODE='plot'.

    ``results`` contains step_XX/final_result.npz. References come from this
    project's abaqus directory. Relative paths are anchored at the project,
    independently of PyCharm's working directory. With output=None, each pair
    of PNGs is saved beside its source snapshot and metrics.csv under results.
    If output is given, step_XX subdirectories and metrics.csv go there instead.
    No training occurs. Success returns 0.
    """
    try:
        steps=list(steps)
    except TypeError as error:
        raise ValueError('steps must be a sequence of unique positive integers') from error
    if (not steps or any(not isinstance(step,(int,np.integer))
                         or isinstance(step,(bool,np.bool_)) or step<1 for step in steps)
            or len(set(steps))!=len(steps)):
        raise ValueError('steps must be a sequence of unique positive integers')
    if not isinstance(dpi,(int,float,np.integer,np.floating)) or not np.isfinite(dpi) or dpi<=0:
        raise ValueError('dpi must be a positive finite number')
    results=Path(results)
    results=(results if results.is_absolute() else ROOT/results).resolve()
    if output is not None:
        output=Path(output)
        output=(output if output.is_absolute() else ROOT/output).resolve()
        if output.suffix.lower() in ('.png','.svg','.pdf') or output.is_file():
            raise ValueError('output must be a directory for two PNGs per step')
    jobs=[]
    for step in steps:
        folder=results/('step_%02d'%step)
        snapshot=folder/'final_result.npz'
        reference=ROOT/'abaqus'/('abaqus_step_%02d.npz'%step)
        # Preflight all requested inputs before creating any outputs.
        if not snapshot.is_file():
            raise FileNotFoundError('Snapshot not found: '+str(snapshot))
        if not reference.is_file():
            raise FileNotFoundError('ABAQUS reference not found: '+str(reference))
        destination=(output/folder.name) if output is not None else folder
        jobs.append((int(step),snapshot,reference,destination))
    metric_path=(output if output is not None else results)/'metrics.csv'
    from nodal_recovery import recover_snapshot
    rows=[]
    for requested_step,snapshot,reference,destination in jobs:
        data=recover_snapshot(snapshot,reference)
        step=int(data['metadata']['step'])
        if step!=requested_step:
            raise ValueError('Saved snapshot/reference step differs from requested Step %d'%requested_step)
        errors=metrics_from_fields(data)
        errors.update(reaction_metrics(snapshot,reference))
        if not metrics_only:
            from plot_fields import render_comparisons
            render_comparisons(data,destination,step,dpi=dpi)
        rows.append(dict(step=step,**errors))
        print('Step %d full-node relative L2: '%step+
              ', '.join('%s %.4f%%'%(field,100*errors[key])
                        for field,key in zip(FIELDS,METRIC_KEYS)),flush=True)
        print('Step %d top-patch reaction: NN %.8g kN; ABAQUS %.8g kN; '
              'absolute error %.8g kN; relative error %.6g%%'%
              (step,*(errors[key] for key in REACTION_KEYS)),flush=True)
    write_metrics(metric_path,rows)
    print('Saved L2 and reaction metrics: '+str(metric_path.resolve()),flush=True)
    return 0
