"""Evaluate continuous equilibrium for the FEM-NN, DFEM or strong-form PINN beam solution."""
import hashlib
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.io import loadmat, savemat
from scipy.spatial import cKDTree
import torch


WORK = Path(__file__).resolve().parent
CASE = WORK.parent
DENSE = CASE / "data/refined_q4_reference.mat"
sys.dont_write_bytecode = True
sys.path.insert(0, str(CASE))
from model import DisplacementNet, evaluate_fields


def nodal_fields(model, xy, batch_size=1024):
    """Return nondimensional stress and its divergence; both use nd coordinates."""
    nu = model.config["poisson_ratio"]
    mu, lam = 1 / (2 * (1 + nu)), nu / (1 - nu**2)
    stresses, divergences = [], []
    for start in range(0, len(xy), batch_size):
        physical = torch.as_tensor(xy[start:start + batch_size], dtype=torch.float64)
        points = model.physical_to_nondim(physical).detach().requires_grad_(True)
        uv = model.displacement_nd(points)
        u_grad, v_grad = [torch.autograd.grad(uv[:, k].sum(), points, create_graph=True)[0] for k in (0, 1)]
        sigma_xx = (lam + 2 * mu) * u_grad[:, 0] + lam * v_grad[:, 1]
        sigma_yy = lam * u_grad[:, 0] + (lam + 2 * mu) * v_grad[:, 1]
        sigma_xy = mu * (u_grad[:, 1] + v_grad[:, 0])
        grad_xx = torch.autograd.grad(sigma_xx.sum(), points, retain_graph=True)[0]
        grad_yy = torch.autograd.grad(sigma_yy.sum(), points, retain_graph=True)[0]
        grad_xy = torch.autograd.grad(sigma_xy.sum(), points)[0]
        divergence = torch.stack((grad_xx[:, 0] + grad_xy[:, 1], grad_xy[:, 0] + grad_yy[:, 1]), 1)
        stresses.append(torch.stack((sigma_xx, sigma_yy, sigma_xy), 1).detach().numpy())
        divergences.append(divergence.detach().numpy())
    return np.concatenate(stresses), np.concatenate(divergences)


def quadrature_points(xy, quads, order):
    """Interior tensor-product Gauss points and physical area weights of each Q4."""
    coords = xy[quads]
    loc, wt = np.polynomial.legendre.leggauss(order)
    rx = np.array([-1., 1., 1., -1.])
    sy = np.array([-1., -1., 1., 1.])
    points, weights = [], []
    for r, wr in zip(loc, wt):
        for s, ws in zip(loc, wt):
            N = (1 + rx*r) * (1 + sy*s) / 4
            dr = np.einsum("i,eij->ej", rx * (1 + sy*s) / 4, coords)
            ds = np.einsum("i,eij->ej", sy * (1 + rx*r) / 4, coords)
            det = dr[:, 0] * ds[:, 1] - dr[:, 1] * ds[:, 0]
            assert (det > 0).all()
            points.append(np.einsum("i,eij->ej", N, coords))
            weights.append(wr * ws * det)
    return np.concatenate(points), np.concatenate(weights)


def stats(div, area):
    weights = area / area.sum()
    norm = np.linalg.norm(div, axis=1)
    order = np.argsort(norm)
    cdf = np.cumsum(weights[order])
    median, p95, p99 = np.interp([0.5, 0.95, 0.99], cdf, norm[order])
    high = order[::-1]
    integral = np.cumsum(weights[high] * norm[high]**2)
    top_share = np.interp(0.01, np.cumsum(weights[high]), integral / integral[-1])
    return dict(rms_xy=np.sqrt(weights @ (div**2)).tolist(), rms_norm=float(np.sqrt(weights @ (norm**2))),
                median_norm=median, p95_norm=p95, p99_norm=p99,
                area_fraction_norm_le_0p1=weights[norm <= 0.1].sum(), top_1pct_area_squared_norm_share=top_share,
                area_fraction_norm_le_one=weights[norm <= 1].sum(),
                area_m2=area.sum())


def check_finite_difference(model, pts, divergence, h=0.00002):
    """Differentiate the existing dimensional-stress routine in nd coordinates."""
    def stress_at(shift):
        fields = evaluate_fields(model, pts + model.config["length_ref"] * shift)
        return np.column_stack([fields[k] for k in ("sigma_x", "sigma_y", "sigma_xy")]) / model.config["pressure_ref"]

    derivatives = []
    for delta in h * np.eye(2):
        derivatives.append((stress_at(-2*delta) - 8*stress_at(-delta) + 8*stress_at(delta) - stress_at(2*delta)) / (12*h))
    dx, dy = derivatives
    fd = np.column_stack((dx[:, 0] + dy[:, 2], dx[:, 2] + dy[:, 1]))
    max_error = np.abs(fd - divergence).max(axis=0)
    assert np.allclose(fd, divergence, rtol=2e-7, atol=1e-7), max_error
    return max_error


def strong_form_terms(mesh):
    """Unweighted residual norms on interior nodes and open traction boundaries."""
    xy = mesh["xy_m"]
    x, y = xy.T
    left, right, bottom, top = x == 0, x == 2, y == 0, y == 1
    radial = xy - [0.5, 0.5]
    radii = np.linalg.norm(radial, axis=1)
    hole = np.abs(radii - 0.1) < 1e-6
    interior = ~(left | right | bottom | top | hole)
    corners = (left | right) & (bottom | top)
    top, right, left = top & ~corners, right & ~corners, left & ~corners
    xx, yy, shear = mesh["sigma_nd"].T
    nx, ny = (-radial[hole] / radii[hole, None]).T
    hole_traction = np.column_stack((xx[hole]*nx + shear[hole]*ny, shear[hole]*nx + yy[hole]*ny))
    return {
        "pde": float(np.linalg.norm(mesh["div_sigma_nd"][interior])),
        "top": float(np.linalg.norm(np.column_stack((shear[top] + mesh["xy_nd"][top, 0], yy[top])))),
        "right": float(np.linalg.norm(np.column_stack((xx[right], shear[right])))),
        "hole": float(np.linalg.norm(hole_traction)),
        "left": float(np.linalg.norm(shear[left])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("femnn", "dfem", "pinn"), default="femnn")
    parser.add_argument("--output", type=Path, help="Override the method-specific output MAT file")
    args = parser.parse_args()
    torch.set_num_threads(2)
    run = CASE / "results" / args.method
    ck_path = run / "model.pt"
    prefix = "" if args.method == "femnn" else args.method + "_"
    default_name = prefix + "stress_divergence_nd.mat"
    output = args.output or WORK / default_name
    saved = torch.load(ck_path, map_location="cpu", weights_only=True)
    objective_tags = {"femnn": None, "dfem": "discrete_potential_energy", "pinn": "strong_form_equilibrium"}
    assert saved.get("objective") == objective_tags[args.method]
    config = saved["model_config"]
    assert config["length_ref"] == 2 and config["pressure_ref"] == 20 and config["displacement_ref"] == 0.04
    assert saved["training"]["adam_steps"] == 50000 and saved["training"]["lbfgs_steps"] == 0
    model = DisplacementNet(config).eval()
    model.load_state_dict(saved["state_dict"])
    model.requires_grad_(False)
    c = loadmat(CASE / "data/coarse_system.mat")
    f = loadmat(DENSE, variable_names=["nodes", "elements"])
    meshes = {"coarse": (c["node_coord"], c["element"]), "refined": (f["nodes"], f["elements"] - 1)}
    summary = {}
    data = {"method": args.method, "model_checkpoint_sha256": hashlib.sha256(ck_path.read_bytes()).hexdigest(),
            "adam_steps": 50000, "training_seed": config["seed"], "poisson_ratio": config["poisson_ratio"],
            "L_ref_m": 2., "U_ref_m": .04, "sigma_ref_Pa": 20., "young_modulus_Pa": 1000.,
            "columns_divergence": "r_x, r_y", "columns_sigma_nd": "sigma_xx, sigma_yy, sigma_xy",
            "quadrature": "3x3 Gauss in each Q4, derivatives evaluated directly at each point",
            "indexing": "one-based element connectivity", "body_force": "zero"}
    for key, (xy, quad) in meshes.items():
        quad = quad.astype(np.int64)
        assert quad.min() == 0 and quad.max() == len(xy) - 1
        sigma, div = nodal_fields(model, xy)
        gp, area = quadrature_points(xy, quad, 3)
        _, inner = nodal_fields(model, gp)
        assert np.isfinite(inner).all() and np.isfinite(div).all()
        summary[key] = dict(nodes=len(xy), elements=len(quad), minimum=div.min(axis=0).tolist(),
                            maximum=div.max(axis=0).tolist(), nodal_rms=np.sqrt(np.mean(div**2, axis=0)).tolist(),
                            abs_peak_xy_m=xy[np.abs(div).argmax(axis=0)].tolist(), interior=stats(inner, area))
        peak = np.linalg.norm(inner,axis=1).argmax()
        summary[key]["interior"]["largest_sampled_norm"] = float(np.linalg.norm(inner[peak]))
        summary[key]["interior"]["largest_sampled_norm_xy_m"] = gp[peak].tolist()
        data[key] = dict(xy_m=xy, xy_nd=(xy-config["origin"])/2, elements=quad+1, sigma_nd=sigma, div_sigma_nd=div,
                         gauss_xy_m=gp, gauss_weight_m2=area, gauss_div_sigma_nd=inner)
        print(key, summary[key], flush=True)
    fine = data["refined"]
    coarse = data["coarse"]
    dist, idx = cKDTree(fine["xy_m"]).query(coarse["xy_m"])
    assert np.array_equal(dist, np.zeros(len(dist)))
    shared_error = np.max(np.abs(fine["div_sigma_nd"][idx] - coarse["div_sigma_nd"]), axis=0)
    assert shared_error.max() < 1e-10
    stored = loadmat(run / "prediction_15152.mat")
    assert np.array_equal(stored["node_coord"], fine["xy_m"])
    old_sigma = np.column_stack([stored[k] for k in ("sigma_x", "sigma_y", "sigma_xy")])
    assert np.allclose(old_sigma, 20*fine["sigma_nd"], atol=1e-10, rtol=1e-12)
    gp = fine["gauss_xy_m"]
    test_indices = np.r_[np.random.default_rng(1234).choice(len(gp),100,replace=False), np.abs(fine["gauss_div_sigma_nd"]).argmax(axis=0)]
    fd_error = check_finite_difference(model, gp[test_indices], fine["gauss_div_sigma_nd"][test_indices])
    # Repeat the fine-mesh integral at a second order to test quadrature sensitivity.
    pts2, w2 = quadrature_points(fine["xy_m"], fine["elements"]-1, 2)
    _, d2 = nodal_fields(model, pts2)
    check2 = stats(d2, w2)["rms_xy"]
    free = np.ravel(c["free_dofs"])
    with torch.no_grad():
        uv_nd = model.displacement_nd(torch.as_tensor(coarse["xy_nd"],dtype=torch.float64)).numpy().ravel()
    fbar = c["F_noreact"].ravel() / config["force_ref"]
    internal = c["K_original"] @ (uv_nd / config["young_modulus"])
    force_res = (internal - fbar)[free]
    residual = float(np.linalg.norm(force_res))
    objective = residual
    if args.method == "dfem":
        objective = 0.5 * (uv_nd @ internal) - uv_nd @ fbar
    summary["checks"] = {"same_point_max_difference":shared_error.tolist(), "FD_max_error":fd_error.tolist(),
                         "fine_2x2_gauss_rms_xy":check2, "free_DOF_residual_norm":residual,
                         "free_DOF_residual_relative_to_external_load":residual/np.linalg.norm(fbar[free])}
    if args.method == "pinn":
        terms = strong_form_terms(coarse)
        summary["checks"]["strong_form_training_terms"] = terms
        for term, value in terms.items():
            np.testing.assert_allclose(value, saved["training"]["final_loss_components"][term], rtol=1e-7, atol=1e-10)
        np.testing.assert_allclose(sum(terms.values()), saved["training"]["final_loss"], rtol=1e-7, atol=1e-10)
    else:
        assert abs(objective - saved["training"]["final_loss"]) < 1e-12
    data["statistics"] = summary
    savemat(output, data, do_compression=True, long_field_names=True)
    print(summary["checks"],flush=True)


if __name__ == "__main__":
    main()
