"""Verify the 80 saved graded-mesh inversions and summarize the paired 20 trials."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.linalg import norm
from scipy.io import loadmat
import torch

from fem_model import build_model
from inverse_femnn import InverseNet


RESULTS = Path(__file__).resolve().parent / "results"
OUT = RESULTS / "graded_20_groups"
METRICS = ("pressure_kpa", "signed_pressure_error_pct", "absolute_pressure_error_pct",
           "relative_equilibrium_residual_pct", "full_displacement_error_L2_pct",
           "noisy_observed_displacement_error_L2_pct", "recovered_observed_displacement_error_L2_pct",
           "observation_fit_rms_um", "objective", "solver_or_training_seconds")


def load_solution(method, weight, folder, fem, group, obs, signature):
    if method == "FE-SOCP":
        mat = loadmat(folder / f"socp_eq{weight}.mat", simplify_cells=True)
        rep = mat["report"]
        if rep["cvx_status"] != "Solved" or rep["solver"] != "SDPT3":
            raise ValueError(f"Unverified CVX solution in {folder}, weight {weight}")
        if group > 1 or "observed" in mat:
            np.testing.assert_array_equal(mat["observed"], obs["obs_idx"])
            np.testing.assert_array_equal(mat["measured"], obs["obs_nd"])
        np.testing.assert_allclose(rep["loss"], rep["cvx_optval"], atol=1e-6, rtol=1e-7)
        u = np.zeros(fem["xy"].size)
        u[fem["free"]] = mat["free_u_nd"]
        return u, rep["p_nd"], rep["solve_seconds"], rep, rep

    run = folder / f"femnn_eq{weight}"
    saved = torch.load(run / "model.pt", map_location="cpu", weights_only=True)
    rep = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    fit = saved["training"]
    if fit != rep["training"] or fit["adam_steps"] != 50000 or fit["seed"] != 1234:
        raise ValueError(f"Training configuration or summary mismatch in {run}")
    if group == 1 and "observations_sha256" not in rep:
        with np.load(run / "observations.npz") as old:
            np.testing.assert_array_equal(old["sampled_nodes"] + 1, obs["sampled_nodes_one_based"])
            np.testing.assert_array_equal(old["observed_dofs"], fem["free"][obs["obs_idx"] - 1])
            np.testing.assert_array_equal(old["measured_m"] / obs["u_ref_m"], obs["obs_nd"])
    elif rep["group_id"] != group or rep["observations_sha256"] != signature:
        raise ValueError(f"Training observations mismatch in {run}")
    net = InverseNet()
    net.load_state_dict(saved["model_state_dict"])
    with torch.no_grad():
        xy = torch.tensor(fem["xy"] / obs["l_ref_m"], dtype=torch.float64)
        u = net(xy).numpy().ravel()
        p = net.eta.exp().item()
    return u, p, fit["training_seconds"], fit, rep


def group_rows(group, fem, common, available_only=False):
    folder = OUT / f"group{group:02d}"
    obs = common if group == 1 else loadmat(folder / "observations.mat", simplify_cells=True)
    if group > 1 and obs["group_id"] != group:
        raise ValueError(f"Group identifier mismatch in {folder}")
    free = fem["free"]
    nodes = np.asarray(obs["sampled_nodes_one_based"]) - 1
    idx = np.asarray(obs["obs_idx"]) - 1
    measured = np.asarray(obs["obs_nd"])
    np.testing.assert_equal(len(np.unique(nodes)), round(0.2 * len(fem["xy"])))
    np.testing.assert_array_equal(free[idx], np.intersect1d(free, (3 * nodes[:, None] + np.arange(3)).ravel()))
    np.testing.assert_equal(len(measured), len(idx))
    for name in ("u_ref_m", "p_ref_pa", "l_ref_m"):
        np.testing.assert_equal(obs[name], common[name])
    signature = hashlib.sha256(free[idx].astype("<i8").tobytes() + measured.astype("<f8").tobytes()).hexdigest()
    true_u = fem["U_true"].ravel()
    observed_dofs = free[idx]
    observed_true = true_u[observed_dofs]
    observed_true_norm = norm(observed_true)
    if observed_true_norm == 0:
        raise ValueError(f"Zero reference displacement norm on observed DOFs in group {group}")
    noisy_error = 100 * norm(obs["u_ref_m"] * measured - observed_true) / observed_true_norm
    fixed = np.ones(len(true_u), dtype=bool)
    fixed[free] = False
    rows = []
    for method in ("FEM-NN", "FE-SOCP"):
        for weight in (1, 5):
            marker = (folder / f"femnn_eq{weight}" / "summary.json" if method == "FEM-NN"
                      else folder / f"socp_eq{weight}.mat")
            if available_only and not marker.is_file():
                continue
            u, p, seconds, fit, rep = load_solution(method, weight, folder, fem, group, obs, signature)
            np.testing.assert_array_equal(u[fixed], 0.0)
            np.testing.assert_equal(fit["equilibrium_weight"], weight)
            load = p * common["f"]
            eq = norm(common["A"] @ u[free] - load)
            data = norm(u[free[idx]] - measured)
            obj = weight * eq + data
            pressure = p * common["p_ref_pa"]
            eq_rel = eq / norm(load)
            rms = common["u_ref_m"] * data / np.sqrt(len(idx))
            np.testing.assert_allclose([eq, data, obj], [fit["equilibrium_norm"], fit["data_norm"], fit["loss"]],
                                       atol=2e-12, rtol=1e-8)
            np.testing.assert_allclose([pressure, eq_rel, rms], [rep["p_hat_pa"], rep["relative_free_equilibrium_residual"],
                                       rep["observation_fit_rms_m"]], atol=1e-14, rtol=1e-8)
            bias = 100 * (pressure / fem["P_true"] - 1)
            full = 100 * norm(common["u_ref_m"] * u - true_u) / norm(true_u)
            recovered_error = 100 * norm(obs["u_ref_m"] * u[observed_dofs] - observed_true) / observed_true_norm
            row = dict(group=group, method=method, equilibrium_weight=weight, sampled_nodes=len(nodes),
                       observed_dofs=len(idx), observations_sha256=signature, pressure_kpa=pressure / 1000,
                       signed_pressure_error_pct=bias, absolute_pressure_error_pct=abs(bias),
                       relative_equilibrium_residual_pct=100 * eq_rel, full_displacement_error_L2_pct=full,
                       noisy_observed_displacement_error_L2_pct=noisy_error,
                       recovered_observed_displacement_error_L2_pct=recovered_error,
                       observation_fit_rms_um=rms * 1e6, objective=obj, solver_or_training_seconds=seconds)
            if not all(np.isfinite(row[key]) for key in METRICS) or not (seconds > 0 and p > 0):
                raise ValueError(f"Invalid solution for group {group}, {method}, weight {weight}")
            rows.append(row)
    objectives = {(r["method"], r["equilibrium_weight"]): r["objective"] for r in rows}
    for weight in (1, 5):
        nn = objectives.get(("FEM-NN", weight))
        cvx = objectives.get(("FE-SOCP", weight))
        if nn is not None and cvx is not None and nn + 1e-6 < cvx:
            raise ValueError(f"CVX optimality mismatch in group {group}")
    return rows


def aggregate(rows):
    summary = []
    for method in ("FEM-NN", "FE-SOCP"):
        for weight in (1, 5):
            subset = [r for r in rows if r["method"] == method and r["equilibrium_weight"] == weight]
            np.testing.assert_array_equal([r["group"] for r in subset], np.arange(1, 21))
            entry = dict(method=method, equilibrium_weight=weight, groups=len(subset))
            for key in METRICS:
                values = [r[key] for r in subset]
                entry[key + "_mean"] = np.mean(values)
                entry[key + "_sample_sd"] = np.std(values, ddof=1)
            summary.append(entry)
    return summary


def write_csv(path, rows):
    staged = path.with_suffix(".tmp")
    with staged.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    staged.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--available", action="store_true", help="Save verified individual runs while training continues.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    fem = build_model(n_tangent=7, n_radial=12, radial_growth=1.14)
    common = loadmat(OUT / "group01" / "inverse_input.mat", simplify_cells=True)
    np.testing.assert_array_equal(common["free_dofs_one_based"], fem["free"] + 1)
    rows = [row for g in range(1, 21) for row in group_rows(g, fem, common, args.available)]
    if args.available and len(rows) < 80:
        if rows:
            write_csv(OUT / "per_run_metrics.csv", rows)
        print(f"Verified {len(rows)} of 80 individual inversions.")
        return
    np.testing.assert_equal(len({r["observations_sha256"] for r in rows}), 20)
    summary = aggregate(rows)
    write_csv(OUT / "per_run_metrics.csv", rows)
    write_csv(OUT / "aggregate_metrics.csv", summary)
    print(f"Verified {len(rows)} inversions and {len(summary)} aggregate rows in {OUT}.")


if __name__ == "__main__":
    main()
