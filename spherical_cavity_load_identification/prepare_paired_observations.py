"""Prepare one shared noisy observation file per group on the graded Hex8 mesh."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import loadmat, savemat

from fem_model import build_model

NODE_SEED = 2026
NOISE_SEED = 2027
NOISE_FRACTION = 0.03
RESULTS = Path(__file__).resolve().parent / "results"
NOISE_LEVELS = (3, 9)
SWEEP_GROUPS = range(2, 7)


def groups_for_noise(noise):
    if noise not in NOISE_LEVELS:
        raise ValueError(f"Unsupported noise percentage: {noise}")
    return range(1, 21) if noise == 3 else SWEEP_GROUPS


def weights_for_group(noise, group):
    if group not in groups_for_noise(noise):
        raise ValueError(f"Group {group} is outside the {noise}% study.")
    if group not in SWEEP_GROUPS:
        return (1, 5)
    return (1, 5, 10, 1000, 3000, 5000) if noise == 3 else (1, 5, 10, 1000, 3000)


def noise_dir(noise):
    return RESULTS / f"noise_{noise:02d}pct"


def selected_noise_levels(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--noise", type=int, choices=NOISE_LEVELS, help="Noise percentage (default: both levels).")
    noise = parser.parse_args().noise
    return NOISE_LEVELS if noise is None else (noise,)


def observe_group(xy, free, true_u, node_seed, noise_seed, u_ref, noise_fraction=NOISE_FRACTION):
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
    return nodes, observed, clean + noise_fraction * u_ref * noise, u_ref


def save_or_verify(path, payload):
    """Keep an existing MAT file byte-for-byte when its contents match."""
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
        return saved
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as working:
        temp = Path(working) / path.name
        savemat(temp, payload, appendmat=False, oned_as="column", do_compression=True)
        temp.replace(path)
    return payload


def prepare_noise(noise, fem, scales):
    output = noise_dir(noise)
    free = fem["free"]
    u_ref = scales["u_ref_m"]
    fraction = noise / 100
    rows = []
    for group in groups_for_noise(noise):
        node_seed = NODE_SEED + 2 * (group - 1)
        noise_seed = NOISE_SEED + 2 * (group - 1)
        nodes, dofs, measured, u_ref = observe_group(
            fem["xy"], free, fem["U_true"], node_seed, noise_seed, u_ref, fraction)
        positions = np.searchsorted(free, dofs)
        np.testing.assert_array_equal(free[positions], dofs)
        payload = dict(sampled_nodes_one_based=nodes + 1, obs_idx=positions + 1,
                       obs_nd=measured / u_ref, group_id=group, node_seed=node_seed,
                       noise_seed=noise_seed, noise_fraction=fraction, **scales)
        path = output / f"group{group:02d}" / "observations.mat"
        saved = save_or_verify(path, payload)
        measured = u_ref * saved["obs_nd"]
        clean = fem["U_true"].ravel()[dofs]
        observed_error_pct = 100 * np.linalg.norm(measured - clean) / np.linalg.norm(clean)
        rows.append(dict(group=group, node_seed=node_seed, noise_seed=noise_seed,
                         nodes=len(nodes), observed_free_dofs=len(dofs),
                         observed_axial_dofs=np.count_nonzero(dofs % 3 == 2),
                         u_ref_m=u_ref, pressure_ref_pa=payload["p_ref_pa"],
                         noise_sd_m=fraction * u_ref,
                         noisy_observed_displacement_error_L2_pct=observed_error_pct,
                         file=path.relative_to(output).as_posix()))
    with TemporaryDirectory(dir=output) as working:
        manifest = Path(working) / "observation_groups.csv"
        with manifest.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        manifest.replace(output / manifest.name)
    print(f"Verified {len(rows)} groups at {noise}% noise, U_ref = {u_ref:.12g} m.")


def main():
    levels = selected_noise_levels(__doc__)
    fem = build_model(n_tangent=7, n_radial=12, radial_growth=1.14)
    free = fem["free"]
    *_, u_ref = observe_group(fem["xy"], free, fem["U_true"], NODE_SEED, NOISE_SEED, None)
    p_ref = fem["E"] * u_ref / fem["a"]
    f_ref = p_ref * fem["a"]**2
    scales = dict(u_ref_m=u_ref, p_ref_pa=p_ref, l_ref_m=fem["a"])
    system = save_or_verify(RESULTS / "hex8_system.mat", dict(
        A=(fem["K"][free][:, free] * (u_ref / f_ref)).tocsc(),
        f=fem["f_unit"][free] * (p_ref / f_ref), free_dofs_one_based=free + 1, **scales))
    for noise in levels:
        prepare_noise(noise, fem, {key: float(system[key]) for key in scales})


if __name__ == "__main__":
    main()
