"""Repeat the graded-mesh FEM-NN inversions on saved group observations."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat

from fem_model import build_model
from inverse_femnn import train_inverse


RESULTS = Path(__file__).resolve().parent / "results" / "graded_20_groups"


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("These paired runs require the CUDA training environment.")
    fem = build_model(n_tangent=7, n_radial=12, radial_growth=1.14)
    system_file = RESULTS / "group01" / "inverse_input.mat"
    original = loadmat(system_file, simplify_cells=True)
    u_ref, p_ref, l_ref = (original[k] for k in ("u_ref_m", "p_ref_pa", "l_ref_m"))
    force_ref = p_ref * l_ref ** 2
    stiffness = fem["K"] * (u_ref / force_ref)
    load = fem["f_unit"] * (p_ref / force_ref)
    free = fem["free"]
    np.testing.assert_array_equal(original["free_dofs_one_based"] - 1, free)
    for group in range(1, 21):
        folder = RESULTS / f"group{group:02d}"
        mat = system_file if group == 1 else folder / "observations.mat"
        obs = original if group == 1 else loadmat(mat, simplify_cells=True)
        assert int(obs.get("group_id", 1)) == group
        assert (obs["u_ref_m"], obs["p_ref_pa"], obs["l_ref_m"]) == (u_ref, p_ref, l_ref)
        index = np.asarray(obs["obs_idx"], dtype=np.int64).reshape(-1) - 1
        assert np.all((index >= 0) & (index < len(free)))
        observed = free[index]
        nodes = np.asarray(obs["sampled_nodes_one_based"], dtype=np.int64).reshape(-1) - 1
        assert len(np.unique(nodes)) == round(0.2 * len(fem["xy"]))
        np.testing.assert_array_equal(observed, np.intersect1d(free, (3 * nodes[:, None] + np.arange(3)).ravel()))
        data = np.asarray(obs["obs_nd"], dtype=np.float64).reshape(-1)
        assert data.size == len(observed) and np.isfinite(data).all()
        signature = hashlib.sha256(observed.astype("<i8").tobytes() + data.astype("<f8").tobytes()).hexdigest()
        file_hash = hashlib.sha256(mat.read_bytes()).hexdigest()
        for weight in (1, 5):
            dest = folder / f"femnn_eq{weight}"
            result = dest / "summary.json"
            if result.exists():
                old = json.loads(result.read_text(encoding="utf-8"))
                if group == 1 and "observations_sha256" not in old:
                    with np.load(dest / "observations.npz") as recorded:
                        np.testing.assert_array_equal(recorded["sampled_nodes"], nodes)
                        np.testing.assert_array_equal(recorded["observed_dofs"], observed)
                        np.testing.assert_array_equal(recorded["measured_m"] / u_ref, data)
                elif old["group_id"] != group or old["observations_sha256"] != signature:
                    raise ValueError(f"Observation mismatch in {dest}")
                if (old["u_ref_m"] != u_ref or old["p_ref_pa"] != p_ref or
                        old["training"]["equilibrium_weight"] != weight or old["training"]["adam_steps"] != 50000):
                    raise ValueError(f"Incompatible existing result in {dest}")
                if (dest / "model.pt").is_file() and (dest / "history.csv").is_file():
                    continue
            print(f"Group {group:02d}, weight {weight}, {len(data)} observations", flush=True)
            fit = train_inverse(fem["xy"] / l_ref, stiffness, load, free, observed, data, dest,
                                nsteps=50000, equilibrium_weight=weight)
            pressure = p_ref * fit["p_hat"]
            summary = dict(group_id=group, observations_sha256=signature, observations_mat_sha256=file_hash,
                           sampled_nodes=len(nodes), observed_dofs=len(observed), free_dofs=len(free),
                           u_ref_m=u_ref, p_ref_pa=p_ref, p_hat_pa=pressure, p_true_pa=fem["P_true"],
                           relative_free_equilibrium_residual=fit["equilibrium_norm"] / np.linalg.norm(fit["p_hat"] * load[free]),
                           observation_fit_rms_m=u_ref * fit["data_norm"] / np.sqrt(len(data)), training=fit)
            pending = dest / "summary.tmp"
            pending.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
            pending.replace(result)
            print(f"Finished group {group:02d}, weight {weight}: {pressure / 1000:.6f} kPa", flush=True)


if __name__ == "__main__":
    main()
