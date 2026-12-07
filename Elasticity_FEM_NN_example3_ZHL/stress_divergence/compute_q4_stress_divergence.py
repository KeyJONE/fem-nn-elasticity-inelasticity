"""Divergence of the recovered Q4 nodal stress field on the refined mesh."""
import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat


WORK = Path(__file__).resolve().parent
REFERENCE = WORK.parent / "data" / "refined_q4_reference.mat"
L_REF = 2.0       # m
SIGMA_REF = 20.0  # Pa
XI = np.array([-1., 1., 1., -1.])
ETA = np.array([-1., -1., 1., 1.])


def recovered_stress_divergence(vertices, nodal_stress, xi, eta):
    """Differentiate the three interpolated stress components at a Gauss point."""
    dshape = np.column_stack((XI * (1 + ETA * eta), ETA * (1 + XI * xi))) / 4
    jacobian = vertices.transpose(0, 2, 1) @ dshape
    det = np.linalg.det(jacobian)
    if np.any(det <= 0):
        raise ValueError("The Q4 mapping must have a positive Jacobian.")
    # Columns are physical derivatives in x and y. Rows are xx, yy and xy.
    grad = (nodal_stress.transpose(0, 2, 1) @ dshape) @ np.linalg.inv(jacobian)
    divergence = np.column_stack((grad[:, 0, 0] + grad[:, 2, 1],
                                  grad[:, 2, 0] + grad[:, 1, 1]))
    return divergence * (L_REF / SIGMA_REF), det


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=WORK)
    args = parser.parse_args()
    # The FEM solver already extrapolated the 2x2 Gauss fields to each element's
    # nodes and averaged shared values with element-area weights.
    ref = loadmat(REFERENCE, variable_names=["nodes", "elements", "stressNodal"])
    cells = ref["elements"].astype(np.int64) - 1
    vertices = ref["nodes"][cells]
    stress = ref["stressNodal"][cells]  # Pa, xx/yy/xy (tensor shear stress)
    # Constants drop out of the derivative.
    vertices = vertices - vertices[:, :1]
    stress = stress - stress[:, :1]
    gauss = np.column_stack((XI, ETA)) / np.sqrt(3)
    divergence = np.empty((len(cells), len(gauss), 2))
    area_weights = np.empty((len(cells), len(gauss)))
    for k, (xi, eta) in enumerate(gauss):
        divergence[:, k], area_weights[:, k] = recovered_stress_divergence(vertices, stress, xi, eta)
    # Cell colors use four equal weights; global RMS uses physical quadrature weights.
    cell_mean = divergence.mean(axis=1)
    rms = np.sqrt(np.einsum("eq,eqi->i", area_weights, divergence**2) / area_weights.sum())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    savemat(args.output_dir / "q4_refined_stress_divergence.mat", {
        "reference_mesh": "data/refined_q4_reference.mat (same element and local node ordering)",
        "stress_source": "stressNodal: 2x2 Gauss extrapolation, area-weighted nodal averaging",
        "cell_average": "arithmetic mean of the four signed Gauss-point values per component",
        "gauss_xi_eta": gauss, "gauss_weight_m2": area_weights,
        "gauss_div_sigma_nd": divergence, "element_mean_div_sigma_nd": cell_mean,
        "rms_xy": rms, "rms_norm": np.linalg.norm(rms), "L_ref_m": L_REF, "sigma_ref_Pa": SIGMA_REF,
    }, do_compression=True)
    print(f"{len(cells):,} Q4 elements. Recovered-stress RMS: r_x={rms[0]:.8f}, "
          f"r_y={rms[1]:.8f}, vector={np.linalg.norm(rms):.8f}.")


if __name__ == "__main__":
    main()
