"""Recompute per-run errors and the 20-group baseline from the archived solutions."""
import argparse
import csv
import hashlib
import io
from pathlib import Path

import numpy as np
from numpy.linalg import norm
from scipy.io import loadmat
import torch

from fem_model import build_model
from inverse_femnn import InverseNet
from prepare_paired_observations import groups_for_noise, noise_dir, observe_group, weights_for_group


RESULTS = Path(__file__).resolve().parent / "results"
METRICS = ("pressure_kpa", "signed_pressure_error_pct", "absolute_pressure_error_pct",
           "relative_equilibrium_residual_pct", "full_displacement_error_L2_pct",
           "noisy_observed_displacement_error_L2_pct", "recovered_observed_displacement_error_L2_pct",
           "observation_fit_rms_um", "objective", "solver_or_training_seconds")


def load_solution(method, weight, folder, fem, group, obs, signature, mat_hash):
    if method == "FE-SOCP":
        mat = loadmat(folder / f"socp_w{weight}.mat", simplify_cells=True)
        rep = mat["report"]
        if rep["cvx_status"] != "Solved" or rep["solver"] != "SDPT3":
            raise ValueError(f"Unverified CVX solution in {folder}, weight {weight}")
        np.testing.assert_array_equal(mat["observed"], obs["obs_idx"])
        np.testing.assert_array_equal(mat["measured"], obs["obs_nd"])
        np.testing.assert_allclose(rep["loss"], rep["cvx_optval"], atol=1e-6, rtol=1e-7)
        u = np.zeros(fem["xy"].size)
        u[fem["free"]] = mat["free_u_nd"]
        return u, rep["p_nd"], rep["solve_seconds"], rep, rep

    run = folder / f"femnn_w{weight}.pt"
    saved = torch.load(run, map_location="cpu", weights_only=True)
    rep = saved["report"]
    fit = saved["training"]
    if (fit["adam_steps"] != 50000 or fit["seed"] != 1234 or fit["adam_milestones"] != [20000, 35000]
            or fit["adam_initial_lr"] != 0.001 or fit["initial_p_nd"] != 0.5):
        raise ValueError(f"Unexpected training configuration in {run}")
    if (rep["group_id"] != group or rep["observations_sha256"] != signature
            or rep["observations_mat_sha256"] != mat_hash):
        raise ValueError(f"Training observations mismatch in {run}")
    history = list(csv.DictReader(io.StringIO(saved["history_csv"])))
    if not history or history[0]["step"] != "0" or history[-1]["step"] != "50000":
        raise ValueError(f"Incomplete training history in {run}")
    np.testing.assert_allclose(float(history[-1]["loss"]), fit["loss"], atol=2e-10, rtol=1e-8)
    net = InverseNet()
    net.load_state_dict(saved["model_state_dict"])
    with torch.no_grad():
        xy = torch.tensor(fem["xy"] / obs["l_ref_m"], dtype=torch.float64)
        u = net(xy).numpy().ravel()
        p = net.eta.exp().item()
    return u, p, fit["training_seconds"], fit, rep


def group_rows(noise, group, fem, common, available_only=False):
    folder = noise_dir(noise) / f"group{group:02d}"
    observation_file = folder / "observations.mat"
    obs = loadmat(observation_file, simplify_cells=True)
    mat_hash = hashlib.sha256(observation_file.read_bytes()).hexdigest()
    node_seed = 2026 + 2 * (group - 1)
    noise_seed = node_seed + 1
    np.testing.assert_equal((obs["group_id"], obs["node_seed"], obs["noise_seed"], obs["noise_fraction"]),
                            (group, node_seed, noise_seed, noise / 100))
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
    expected_nodes, expected_dofs, expected_m, _ = observe_group(
        fem["xy"], free, true_u, node_seed, noise_seed, common["u_ref_m"], noise / 100)
    np.testing.assert_array_equal(nodes, expected_nodes)
    np.testing.assert_array_equal(observed_dofs, expected_dofs)
    np.testing.assert_allclose(measured, expected_m / common["u_ref_m"], atol=2e-14, rtol=1e-12)
    observed_true = true_u[observed_dofs]
    observed_true_norm = norm(observed_true)
    if observed_true_norm == 0:
        raise ValueError(f"Zero reference displacement norm on observed DOFs in group {group}")
    noisy_error = 100 * norm(obs["u_ref_m"] * measured - observed_true) / observed_true_norm
    fixed = np.ones(len(true_u), dtype=bool)
    fixed[free] = False
    rows = []
    for method in ("FEM-NN", "FE-SOCP"):
        for weight in weights_for_group(noise, group):
            marker = folder / (f"femnn_w{weight}.pt" if method == "FEM-NN" else f"socp_w{weight}.mat")
            if available_only and not marker.is_file():
                continue
            u, p, seconds, fit, rep = load_solution(method, weight, folder, fem, group, obs, signature, mat_hash)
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
                                       atol=2e-10, rtol=1e-8)
            np.testing.assert_allclose([pressure, eq_rel, rms], [rep["p_hat_pa"], rep["relative_free_equilibrium_residual"],
                                       rep["observation_fit_rms_m"]], atol=3e-13, rtol=1e-8)
            bias = 100 * (pressure / fem["P_true"] - 1)
            full = 100 * norm(common["u_ref_m"] * u - true_u) / norm(true_u)
            recovered_error = 100 * norm(obs["u_ref_m"] * u[observed_dofs] - observed_true) / observed_true_norm
            row = dict(group=group, method=method, equilibrium_weight=weight, noise_fraction=noise / 100, sampled_nodes=len(nodes),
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
    for weight in weights_for_group(noise, group):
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
    parser.add_argument("--noise", type=int, choices=(3, 9), help="Observation noise in percent (default: both).")
    parser.add_argument("--available", action="store_true", help="Save verified individual runs while training continues.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    fem = build_model(n_tangent=7, n_radial=12, radial_growth=1.14)
    common = loadmat(RESULTS / "hex8_system.mat", simplify_cells=True)
    np.testing.assert_array_equal(common["free_dofs_one_based"], fem["free"] + 1)
    _, _, _, uref = observe_group(fem["xy"], fem["free"], fem["U_true"], 2026, 2027, None)
    np.testing.assert_allclose([common["u_ref_m"], common["p_ref_pa"], common["l_ref_m"]],
                               [uref, fem["E"] * uref / fem["a"], fem["a"]], rtol=1e-12)
    force_scale = common["p_ref_pa"] * common["l_ref_m"]**2
    free = fem["free"]
    stiffness = fem["K"][free][:, free] * (uref / force_scale)
    np.testing.assert_allclose((stiffness - common["A"]).data, 0, atol=1e-13)
    np.testing.assert_allclose(common["f"], fem["f_unit"][free] / common["l_ref_m"]**2, rtol=1e-12)
    for noise in ((args.noise,) if args.noise else (3, 9)):
        out = noise_dir(noise)
        groups = groups_for_noise(noise)
        rows = [row for g in groups for row in group_rows(noise, g, fem, common, args.available)]
        expected = sum(2 * len(weights_for_group(noise, g)) for g in groups)
        if len(rows) == expected:
            np.testing.assert_equal(len({r["observations_sha256"] for r in rows}), len(groups))
            if noise == 3:
                write_csv(out / "baseline_summary.csv", aggregate(rows))
        if rows:
            write_csv(out / "per_run_metrics.csv", rows)
        print(f"Verified {len(rows)} of {expected} inversions with {noise}% noise in {out}.")


if __name__ == "__main__":
    main()
