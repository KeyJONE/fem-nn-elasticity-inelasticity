"""Evaluate a displacement checkpoint on the 15,152-node Q4 mesh and at the five top-edge probes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat
import torch

from model import DisplacementNet, evaluate_fields


ROOT = Path(__file__).resolve().parent
DENSE = ROOT / "data" / "refined_q4_reference.mat"
NAMES = ["u", "v", "sigma_xx", "sigma_yy", "sigma_xy"]


def matrix(fields):
    return np.column_stack([fields["displacement"], fields["sigma_x"], fields["sigma_y"], fields["sigma_xy"]])


def evaluate_checkpoint(run):
    checkpoint = torch.load(run / "model.pt", map_location="cpu", weights_only=True)
    config = checkpoint["model_config"]
    training = checkpoint["training"]
    model = DisplacementNet(config)
    model.load_state_dict(checkpoint["state_dict"])
    raw = loadmat(DENSE)
    xy = raw["nodes"]
    truth = np.column_stack([raw["displacement"], raw["stressNodal"]])
    assert xy.shape == (15152, 2) and truth.shape == (15152, 5)
    assert raw["elements"].shape == (14848, 4)
    fields = evaluate_fields(model, xy)
    predicted = matrix(fields)
    assert np.array_equal(fields["node_coord"], xy)
    assert np.all(np.isfinite(predicted))
    bottom = xy[:, 1] == 0
    left = xy[:, 0] == 0
    assert np.all(predicted[bottom, :2] == 0) and np.all(predicted[left, 0] == 0)
    errors = np.abs(predicted - truth)
    relative = np.linalg.norm(errors, axis=0) / np.linalg.norm(truth, axis=0)
    probes = np.column_stack([np.arange(5) / 2, np.ones(5)])
    reference_top = truth[xy[:, 1] == 1]
    x_top = xy[xy[:, 1] == 1, 0]
    sort = np.argsort(x_top)
    probe_ref = np.column_stack([np.interp(probes[:, 0], x_top[sort], reference_top[sort, col]) for col in range(5)])
    probe_prediction = matrix(evaluate_fields(model, probes))
    savemat(run / "prediction_15152.mat", fields, do_compression=True)
    savemat(run / "top_probes.mat", {"xy": probes, "reference": probe_ref, "prediction": probe_prediction}, do_compression=True)
    summary = {
        "evaluation_reference": DENSE.relative_to(ROOT).as_posix(), "reference_sha256": hashlib.sha256(DENSE.read_bytes()).hexdigest(),
        "evaluation_dtype": "float64", "evaluation_device": "cpu", "training_device": training["device"],
        "tanh_layers": len(model.hidden_layers) + 1, "hidden_width": config["width"],
        "parameters": sum(p.numel() for p in model.parameters()), "adam_rows": training["adam_steps"],
        "training_seconds": training["training_seconds"], "lbfgs_steps": training["lbfgs_steps"],
        "checkpoint_sha256": hashlib.sha256((run / "model.pt").read_bytes()).hexdigest(),
        "top_probes_nearest_x_distance_m": [float(np.abs(x_top - probe[0]).min()) for probe in probes],
        "nodal_relative_l2_percent": dict(zip(NAMES, 100 * relative)),
        "max_abs_err": dict(zip(NAMES, errors.max(axis=0))),
        "peak_abs_error_coordinates": dict(zip(NAMES, xy[np.argmax(errors, axis=0)].tolist())),
    }
    (run / "dense_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("method", choices=["femnn", "dfem", "pinn"])
    torch.set_num_threads(1)
    evaluate_checkpoint(ROOT / "results" / arg.parse_args().method)
