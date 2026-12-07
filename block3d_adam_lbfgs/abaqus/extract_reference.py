# -*- coding: utf-8 -*-
"""Extract matched three-dimensional reference fields with ABAQUS Python.

Run from the package directory:
    abaqus python abaqus/extract_reference.py
    abaqus python abaqus/extract_reference.py --odb path/to/result.odb --out new_reference

Compatible with ABAQUS Python 2.7 and Python 3. Existing NPZ/CSV files are
preserved unless --overwrite is explicit. Default source and output are next
to this script, so moving the package does not change its dependencies.
"""
from __future__ import print_function

import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# Abaqus integrationPoint 1..8 order (NOT the Hex8 corner/perimeter order).
# Verified against E/S reconstructed from the original ODB elastic frame.
# This declares the positions of the raw GP records; do not reorder connectivity.
NATURAL_COORDINATES = np.array([
    [-1,-1,-1], [1,-1,-1], [-1,1,-1], [1,1,-1],
    [-1,-1,1], [1,-1,1], [-1,1,1], [1,1,1]], dtype=float) / np.sqrt(3.)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def value_data(value):
    # ODB precision determines which accessor is legal.
    try:
        return value.data
    except Exception:
        return value.dataDouble


def extract_frame(frame, instance, nmap, emap, integration_point):
    displacement = np.full((len(nmap), 3), np.nan, dtype=np.float64)
    reaction = np.full((len(nmap), 3), np.nan, dtype=np.float64)
    peeq = np.full((len(emap), 8), np.nan, dtype=np.float64)
    stress = np.full((len(emap), 8, 6), np.nan, dtype=np.float64)
    counts = dict(U=0, RF=0, PEEQ=0, S=0)
    for name, target in (('U', displacement), ('RF', reaction)):
        for value in frame.fieldOutputs[name].getSubset(region=instance).values:
            row = nmap[value.nodeLabel]
            require(np.isnan(target[row]).all(), 'Duplicate nodal record: ' + name)
            target[row] = value_data(value)
            counts[name] += 1
    components = tuple(frame.fieldOutputs['S'].componentLabels)
    require(components == ('S11','S22','S33','S12','S13','S23'), 'Unexpected 3D stress components')
    for name, target in (('PEEQ', peeq), ('S', stress)):
        values = frame.fieldOutputs[name].getSubset(region=instance, position=integration_point).values
        for value in values:
            row, gp = emap[value.elementLabel], value.integrationPoint - 1
            require(0 <= gp < 8, 'Expected eight integration points per element')
            require(np.isnan(target[row, gp]).all(), 'Duplicate integration-point record: ' + name)
            target[row, gp] = value_data(value)
            counts[name] += 1
    for name, values in [('U',displacement), ('RF',reaction), ('PEEQ',peeq), ('S',stress)]:
        require(np.isfinite(values).all(), 'Missing or nonfinite field: ' + name)
    require(counts == dict(U=len(nmap), RF=len(nmap), PEEQ=8*len(emap), S=8*len(emap)),
            'Unexpected count of nodal/integration-point records')
    return displacement, reaction, peeq, stress, components, counts


def extract_curve(odb, instance, step_names, output_path, overwrite):
    if os.path.exists(output_path) and not overwrite:
        print('Preserved existing curve:', output_path)
        return
    rows, time_offset = [], 0.
    patch = instance.nodeSets['PATCH']
    for step_name in step_names:
        step = odb.steps[step_name]
        for frame in step.frames:
            require('U' in frame.fieldOutputs and 'RF' in frame.fieldOutputs,
                    'Missing U/RF output in curve frame')
            u = [value_data(value)[2] for value in frame.fieldOutputs['U'].getSubset(region=patch).values]
            r = [value_data(value)[2] for value in frame.fieldOutputs['RF'].getSubset(region=patch).values]
            require(len(u) > 0 and len(u) == len(r), 'Missing patch displacement or reaction')
            rows.append(dict(step=step_name, frame_id=frame.frameId, step_time=frame.frameValue,
                             total_time=time_offset+frame.frameValue,
                             settlement_mm=-float(np.mean(u))*1000,
                             compressive_force_kN=-float(np.sum(r))))
        time_offset += step.timePeriod
    stream = open(output_path, 'wb') if sys.version_info[0] < 3 else open(output_path, 'w', newline='')
    try:
        writer = csv.DictWriter(stream, fieldnames=['step','frame_id','step_time','total_time',
                                                   'settlement_mm','compressive_force_kN'])
        writer.writeheader()
        writer.writerows(rows)
    finally:
        stream.close()
    print('Saved curve:', output_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--odb', default=os.path.join(HERE, 'block3d_1p75.odb'))
    parser.add_argument('--out', default=HERE)
    parser.add_argument('--instance', default='SOIL-1')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    # Keep --help usable from ordinary Python; actual extraction needs ABAQUS.
    from odbAccess import openOdb
    from abaqusConstants import INTEGRATION_POINT

    if not os.path.isdir(args.out):
        os.makedirs(args.out)
    odb = openOdb(path=os.path.abspath(args.odb), readOnly=True)
    try:
        instance = odb.rootAssembly.instances[args.instance]
        nodes = sorted(instance.nodes, key=lambda node: node.label)
        elements = sorted(instance.elements, key=lambda element: element.label)
        require(all(element.type in ('C3D8','C3D8H') for element in elements),
                'This extraction requires eight-GP C3D8/C3D8H elements')
        node_labels = np.array([node.label for node in nodes], dtype=np.int64)
        element_labels = np.array([element.label for element in elements], dtype=np.int64)
        coordinates = np.array([node.coordinates for node in nodes], dtype=np.float64)
        connectivity = np.array([element.connectivity for element in elements], dtype=np.int64)
        require(connectivity.shape == (len(elements), 8), 'Expected Hex8 connectivity')
        nmap = dict((int(label), i) for i, label in enumerate(node_labels))
        emap = dict((int(label), i) for i, label in enumerate(element_labels))
        patch_labels = np.array(sorted(node.label for node in instance.nodeSets['PATCH'].nodes), dtype=np.int64)
        bottom_labels = np.array(sorted(node.label for node in instance.nodeSets['BOTTOM'].nodes), dtype=np.int64)
        patch_indices = np.array([nmap[int(label)] for label in patch_labels], dtype=np.int64)
        bottom_indices = np.array([nmap[int(label)] for label in bottom_labels], dtype=np.int64)
        require(len(patch_indices) > 0 and len(bottom_indices) > 0, 'Missing PATCH/BOTTOM nodes')
        step_names = ['SETTLEMENT_%02d' % number for number in range(1, 6)]
        for number, step_name in enumerate(step_names, start=1):
            require(step_name in odb.steps, 'Missing loading step: ' + step_name)
            output_path = os.path.join(args.out, 'abaqus_step_%02d.npz' % number)
            if os.path.exists(output_path) and not args.overwrite:
                print('Preserved existing reference:', output_path)
                continue
            frame = odb.steps[step_name].frames[-1]
            u, rf, peeq, stress, components, counts = extract_frame(frame, instance, nmap, emap, INTEGRATION_POINT)
            settlement = -float(u[patch_indices, 2].mean())
            force = -float(rf[patch_indices, 2].sum())
            np.testing.assert_allclose(u[patch_indices, 2], -settlement, rtol=1e-6, atol=1e-10)
            np.savez_compressed(output_path,
                node_labels=node_labels, coordinates_m=coordinates,
                element_labels=element_labels, connectivity_node_labels=connectivity,
                displacement_m=u, RF_kN=rf, PEEQ_GP=peeq, stress_GP_kPa=stress,
                stress_component_labels=np.array(components),
                integration_point_numbers=np.arange(1, 9, dtype=np.int64),
                integration_point_natural_coordinates=NATURAL_COORDINATES,
                patch_node_labels=patch_labels, bottom_node_labels=bottom_labels,
                settlement_m=np.array(settlement), compressive_force_kN=np.array(force),
                bottom_RF3_kN=np.array(float(rf[bottom_indices, 2].sum())),
                step_name=np.array(step_name), frame_id=np.array(frame.frameId), frame_value=np.array(frame.frameValue),
                source_odb=np.array(os.path.basename(args.odb)),
                ordering=np.array('Ascending node/element labels; GP axis is Abaqus integrationPoint 1..8; stress components S11,S22,S33,S12,S13,S23.'))
            print(json.dumps(dict(path=output_path, step=step_name, settlement_m=settlement,
                                 compressive_force_kN=force, max_PEEQ=float(peeq.max()), counts=counts), indent=2))
        extract_curve(odb, instance, step_names, os.path.join(args.out, 'load_settlement.csv'), args.overwrite)
    finally:
        odb.close()


if __name__ == '__main__':
    main()
