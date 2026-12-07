"""Plot the Example 3 displacement and stress fields against the refined FEM solution."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from publication_pdf import save_cropped

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.tri import Triangulation
import numpy as np
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parents[1]
FEM = ROOT / "data" / "refined_q4_reference.mat"
RESULTS = ROOT / "results"
METHODS = {"femnn": ("Fig11_FEM_NN_residual_fields", "FEM-NN", "residual loss"),
           "dfem": ("Fig12_DFEM_energy_fields", "DFEM", "energy loss"),
           "pinn": ("PINN_strong_form_fields", "PINN", "strong-form loss")}
KEYS = ("u", "v", "sigma_xx", "sigma_yy", "sigma_xy")
LABELS = (r"$u$ (m)", r"$v$ (m)", r"$\sigma_{xx}$ (Pa)",
          r"$\sigma_{yy}$ (Pa)", r"$\sigma_{xy}$ (Pa)")


def read_data(methods=("femnn", "dfem")):
    fem = loadmat(FEM)
    xy = fem["nodes"]
    q4 = fem["elements"].astype(int) - 1
    reference = np.column_stack((fem["displacement"], fem["stressNodal"]))
    assert xy.shape == (15152, 2) and q4.shape == (14848, 4)
    assert q4.min() == 0 and q4.max() == xy.shape[0] - 1
    assert np.isclose(fem["E"].item(), 1000) and np.isclose(fem["nu"].item(), 0.3)
    fields = {"reference": reference}
    for method in methods:
        mat = loadmat(RESULTS / method / "prediction_15152.mat")
        np.testing.assert_allclose(xy, mat["node_coord"], rtol=0, atol=1e-12)
        fields[method] = np.column_stack([mat["displacement"], mat["sigma_x"], mat["sigma_y"], mat["sigma_xy"]])
    assert all(value.shape == (xy.shape[0], 5) and np.isfinite(value).all() for value in fields.values())
    return xy, q4, fields


def error_limits(xy, fields):
    """Choose one physical range and one absolute-error range per component."""
    summary = {}
    methods = [method for method in fields if method != "reference"]
    for j, key in enumerate(KEYS):
        reference = fields["reference"][:, j]
        errors = {m: np.abs(fields[m][:, j] - reference) for m in methods}
        pooled = np.concatenate(list(errors.values()))
        ref_and_predictions = np.concatenate([v[:, j] for v in fields.values()])
        high = float(pooled.max())
        p99 = float(np.quantile(pooled, 0.99))
        maximum_method = max(methods, key=lambda m: errors[m].max())
        max_xy = xy[errors[maximum_method].argmax()]
        # Inspect a boundary concentration at a loaded/free or clamped/free corner.
        corner_distance = min(np.linalg.norm(max_xy - [2, y]) for y in (0, 1))
        cap = len(methods) > 1 and j >= 2 and high > 3 * p99 and corner_distance < 0.12
        summary[key] = {
            "physical_range": [float(ref_and_predictions.min()), float(ref_and_predictions.max())],
            "absolute_error_max": high, "pooled_error_p99": p99,
            "max_error_coordinates": max_xy.tolist(), "max_error_method": maximum_method,
            "limit": p99 if cap else high, "clip_at_p99": bool(cap),
            "maxima_by_method": {m: float(errors[m].max()) for m in methods},
            "percent_above_limit": {m: 100 * float(np.mean(errors[m] > (p99 if cap else high))) for m in methods},
            "relative_L2_percent": {m: 100 * float(np.linalg.norm(v) / np.linalg.norm(reference))
                                    for m, v in errors.items()},
        }
    return summary


def colorbar(fig, xywh, lower, upper, palette):
    cax = fig.add_axes(xywh)
    sm = plt.cm.ScalarMappable(norm=colors.Normalize(lower, upper), cmap=palette)
    ticks = np.linspace(lower, upper, 3)
    cb = fig.colorbar(sm, cax=cax, ticks=ticks, extend="neither")
    cb.outline.set_visible(False)
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")
    cb.solids.set_linewidth(0.12)
    cax.set_frame_on(False)
    magnitude = max(abs(lower), abs(upper))
    exponent = int(np.floor(np.log10(magnitude))) if magnitude < 0.1 else 0
    scale = 10.0 ** exponent
    labels = [f"{v / scale:.3g}" if v != 0 else "0" for v in ticks]
    cb.ax.set_yticklabels(labels, fontfamily="STIXGeneral")
    cb.ax.tick_params(direction="out", length=1.5, width=0.4, pad=3.5, labelsize=8)
    if exponent:
        cb.ax.text(0, 1.10, rf"$\times 10^{{{exponent}}}$", transform=cb.ax.transAxes,
                   fontsize=8, ha="left", va="bottom")


def draw(xy, quads, fields, limits, method, directory):
    stem, name, loss_name = METHODS[method]
    width_mm, height_mm = 160.0, 141.0
    frame = plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4), facecolor="white")
    cols = (15.9, 55.0, 107.2)
    map_width = 36.7
    map_height = map_width / 2
    # Nodal contour interpolation stays inside every Q4, including the polygonal hole boundary.
    triangles = np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    tri = Triangulation(xy[:, 0], xy[:, 1], triangles)
    p0, p1, p2 = xy[triangles[:, 0]], xy[triangles[:, 1]], xy[triangles[:, 2]]
    cross = (p1[:, 0]-p0[:, 0])*(p2[:, 1]-p0[:, 1]) - (p1[:, 1]-p0[:, 1])*(p2[:, 0]-p0[:, 0])
    assert (cross > 0).all()
    for col, title in zip(cols, ("Refined FEM", name + "\n(" + loss_name + ")", "Absolute error")):
        frame.text((col + map_width / 2) / width_mm, 1 - 7.6 / height_mm, title,
                   fontsize=10.8, ha="center", va="center", linespacing=0.99)
    for j, key in enumerate(KEYS):
        info = limits[key]
        lo, hi = info["physical_range"]
        emax = info["limit"]
        bottom = 106.0 - j * 25.55
        y0, h = bottom / height_mm, map_height / height_mm
        frame.text((cols[0] - 2) / width_mm, y0 + h / 2, LABELS[j],
                   fontsize=9.3, ha="right", va="center")
        ref, pred = fields["reference"][:, j], fields[method][:, j]
        rel = info["relative_L2_percent"][method]
        for k, (left, arr) in enumerate(zip(cols, (ref, pred, np.abs(pred - ref)))):
            ax = frame.add_axes([left / width_mm, y0, map_width / width_mm, h])
            ax.set_aspect("equal")
            ax.set_axis_off()
            ax.set_rasterization_zorder(0)
            a, b = (lo, hi) if k < 2 else (0.0, emax)
            palette = "jet" if k < 2 else "YlOrRd"
            clipped = k == 2 and info["clip_at_p99"]
            ax.tricontourf(tri, arr, levels=np.linspace(a, b, 81), cmap=palette, zorder=-1,
                           extend="max" if clipped else "neither", antialiased=False)
            ax.set_xlim(0, 2)
            ax.set_ylim(0, 1)
            if k == 2:
                ax.set_title(rf"$E_{{L_2}} = {rel:.3f}\%$", fontsize=8.5, pad=2.5)
        for x, a, b, color in [(93, lo, hi, "jet"), (145.5, 0, emax, "YlOrRd")]:
            colorbar(frame, [x / width_mm, y0, 1.5 / width_mm, h], a, b, color)
    path = directory / f"{stem}.pdf"
    frame.savefig(path, dpi=600, metadata={"Title": f"{name}: refined FEM, prediction, and absolute error"})
    plt.close(frame)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pinn", action="store_true",
                        help="Plot the strong-form PINN alone, with full linear field and error ranges")
    args = parser.parse_args()
    methods = ("pinn",) if args.pinn else ("femnn", "dfem")
    plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix",
                         "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": 0.45,
                         "figure.facecolor": "white", "pdf.compression": 9})
    xy, q4, fields = read_data(methods)
    limits = error_limits(xy, fields)
    with TemporaryDirectory() as temp:
        raw = [draw(xy, q4, fields, limits, method, Path(temp)) for method in methods]
        save_cropped(raw, ROOT / "figures", shared=len(methods) > 1)


if __name__ == "__main__":
    main()
