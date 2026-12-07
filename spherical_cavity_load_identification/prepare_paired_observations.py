"""Prepare one shared noisy observation file per group on the graded Hex8 mesh."""
import csv
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat

from fem_model import build_model

NODE_SEED = 2026
NOISE_SEED = 2027
NOISE_FRACTION = 0.03


def observe_group(xy, free, true_u, node_seed, noise_seed, u_ref):
    """Draw one set of observations, calibrating on group 1 before adding noise."""
    nodes = np.sort(np.random.default_rng(node_seed).choice(
        len(xy), size=round(0.20 * len(xy)), replace=False))
    observed = np.intersect1d((3 * nodes[:, None] + np.arange(3)).ravel(), free)
    clean = true_u.ravel()[observed]
    if u_ref is None:
        u_ref = float(clean[observed % 3 == 2].max())
    if not np.isfinite(u_ref) or u_ref <= 0:
        raise ValueError("The sampled axial displacement reference must be positive.")
    noise = np.random.default_rng(noise_seed).normal(size=observed.size)
    return nodes, observed, clean + NOISE_FRACTION * u_ref * noise, u_ref


def main():
    results = Path(__file__).resolve().parent / "results"
    output = results / "graded_20_groups"
    output.mkdir(parents=True, exist_ok=True)
    fem = build_model(n_tangent=7, n_radial=12, radial_growth=1.14)
    free = fem["free"]
    rows = []
    u_ref = None
    for group in range(1, 21):
        node_seed = NODE_SEED + 2 * (group - 1)
        noise_seed = NOISE_SEED + 2 * (group - 1)
        nodes, dofs, measured, u_ref = observe_group(
            fem["xy"], free, fem["U_true"], node_seed, noise_seed, u_ref)
        positions = np.searchsorted(free, dofs)
        np.testing.assert_array_equal(free[positions], dofs)
        payload = dict(sampled_nodes_one_based=nodes + 1, obs_idx=positions + 1,
                       obs_nd=measured / u_ref, u_ref_m=u_ref,
                       p_ref_pa=fem["E"] * u_ref / fem["a"], l_ref_m=fem["a"])
        folder = output / f"group{group:02d}"
        folder.mkdir(exist_ok=True)
        if group == 1:
            path = folder / "inverse_input.mat"
            p_ref = payload["p_ref_pa"]
            f_ref = p_ref * fem["a"]**2
            matrix = (fem["K"][free][:, free] * (u_ref / f_ref)).tocsc()
            payload.update(A=matrix, f=fem["f_unit"][free] * (p_ref / f_ref),
                           free_dofs_one_based=free + 1)
        else:
            path = folder / "observations.mat"
            payload.update(group_id=group, node_seed=node_seed, noise_seed=noise_seed,
                           noise_fraction=NOISE_FRACTION)
        if path.exists():
            saved = loadmat(path, simplify_cells=True)
            for key, value in payload.items():
                if key == "A":
                    assert saved[key].shape == value.shape
                    np.testing.assert_allclose((saved[key] - value).data, 0, atol=1e-13, rtol=0)
                elif np.issubdtype(np.asarray(value).dtype, np.floating):
                    np.testing.assert_allclose(saved[key], value, rtol=1e-12, atol=1e-14)
                else:
                    np.testing.assert_array_equal(saved[key], value)
            u_ref = float(saved["u_ref_m"])
            measured = u_ref * saved["obs_nd"]
            payload["p_ref_pa"] = float(saved["p_ref_pa"])
        else:
            temp = path.with_suffix(".tmp")
            savemat(temp, payload, appendmat=False, oned_as="column", do_compression=True)
            temp.replace(path)
        clean = fem["U_true"].ravel()[dofs]
        observed_error_pct = 100 * np.linalg.norm(measured - clean) / np.linalg.norm(clean)
        rows.append(dict(group=group, node_seed=node_seed, noise_seed=noise_seed,
                         nodes=len(nodes), observed_free_dofs=len(dofs),
                         observed_axial_dofs=np.count_nonzero(dofs % 3 == 2),
                         u_ref_m=u_ref, pressure_ref_pa=payload["p_ref_pa"],
                         noise_sd_m=NOISE_FRACTION * u_ref,
                         noisy_observed_displacement_error_L2_pct=observed_error_pct,
                         file=path.relative_to(results).as_posix()))
    with (output / "observation_groups.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {len(rows)} groups with shared U_ref = {u_ref:.12g} m.")


if __name__ == "__main__":
    main()
