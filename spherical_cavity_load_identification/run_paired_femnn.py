"""Repeat the graded-mesh FEM-NN inversions on saved group observations."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.io import loadmat

from fem_model import build_model
from inverse_femnn import train_inverse
from prepare_paired_observations import RESULTS, groups_for_noise, noise_dir, selected_noise_levels, weights_for_group


def run_noise(noise, fem, system):
    u_ref, p_ref, l_ref = (system[k] for k in ("u_ref_m", "p_ref_pa", "l_ref_m"))
    force_ref = p_ref * l_ref ** 2
    stiffness = fem["K"] * (u_ref / force_ref)
    load = fem["f_unit"] * (p_ref / force_ref)
    free = fem["free"]
    np.testing.assert_array_equal(system["free_dofs_one_based"] - 1, free)
    for group in groups_for_noise(noise):
        folder = noise_dir(noise) / f"group{group:02d}"
        mat = folder / "observations.mat"
        obs = loadmat(mat, simplify_cells=True)
        assert int(obs["group_id"]) == group and obs["noise_fraction"] == noise / 100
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
        for weight in weights_for_group(noise, group):
            result = folder / f"femnn_w{weight}.pt"
            if result.exists():
                saved = torch.load(result, map_location="cpu", weights_only=True)
                old, fit = saved["report"], saved["training"]
                if old["group_id"] != group or old["observations_sha256"] != signature:
                    raise ValueError(f"Observation mismatch in {result}")
                if (old["u_ref_m"] != u_ref or old["p_ref_pa"] != p_ref or fit["equilibrium_weight"] != weight
                        or fit["adam_steps"] != 50000 or fit["seed"] != 1234
                        or not saved["model_state_dict"] or not saved["history_csv"]):
                    raise ValueError(f"Incompatible existing result in {result}")
                continue
            if not torch.cuda.is_available():
                raise RuntimeError(f"Training the missing result {result.name} in {folder} requires CUDA.")
            print(f"{noise}% noise, group {group:02d}, weight {weight}, {len(data)} observations", flush=True)
            with TemporaryDirectory(dir=folder) as working:
                dest = Path(working)
                fit = train_inverse(fem["xy"] / l_ref, stiffness, load, free, observed, data, dest,
                                    nsteps=50000, equilibrium_weight=weight)
                pressure = float(p_ref * fit["p_hat"])
                saved = torch.load(dest / "model.pt", map_location="cpu", weights_only=True)
                saved["report"] = dict(
                    group_id=group, observations_sha256=signature, observations_mat_sha256=file_hash,
                    sampled_nodes=len(nodes), observed_dofs=len(observed), free_dofs=len(free),
                    u_ref_m=float(u_ref), p_ref_pa=float(p_ref), p_hat_pa=pressure, p_true_pa=float(fem["P_true"]),
                    relative_free_equilibrium_residual=float(fit["equilibrium_norm"] / np.linalg.norm(fit["p_hat"] * load[free])),
                    observation_fit_rms_m=float(u_ref * fit["data_norm"] / np.sqrt(len(data))))
                saved["history_csv"] = (dest / "history.csv").read_bytes().decode("utf-8")
                torch.save(saved, dest / result.name)
                (dest / result.name).replace(result)
            print(f"Finished group {group:02d}, weight {weight}: {pressure / 1000:.6f} kPa", flush=True)


def main():
    levels = selected_noise_levels(__doc__)
    fem = build_model(n_tangent=7, n_radial=12, radial_growth=1.14)
    system = loadmat(RESULTS / "hex8_system.mat", simplify_cells=True)
    for noise in levels:
        run_noise(noise, fem, system)
    print("All requested FEM-NN checkpoints are available.")


if __name__ == "__main__":
    main()
