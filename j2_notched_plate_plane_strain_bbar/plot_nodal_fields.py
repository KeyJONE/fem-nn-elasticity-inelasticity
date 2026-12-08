"""Plot the nodal FEM and NFEM-EP fields of the plane-strain notched plate."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.ticker import FuncFormatter
import numpy as np


def as_numpy(values):
    if hasattr(values, "detach"):
        return values.detach().cpu().numpy()
    return np.asarray(values)


def BuildTopSurfaceTriangulation(domain):
    """Triangulate only the exposed quadrilateral faces, preserving the notch."""
    nodes = as_numpy(domain["Nodes"])
    cells = as_numpy(domain["EleConn"])
    z_top = nodes[:, 2].max()
    tol = max(np.ptp(nodes[:, 2]) * 1e-8, 1e-12)
    quads, cell_ids = [], []
    for i, cell in enumerate(cells):
        face = cell[np.abs(nodes[cell, 2] - z_top) <= tol]
        if len(face) == 4:
            xy = nodes[face, :2]
            dx, dy = (xy - xy.mean(axis=0)).T
            quads.append(face[np.argsort(np.arctan2(dy, dx))])
            cell_ids.append(i)
    if not quads:
        raise ValueError("The mesh has no quadrilateral top faces.")
    quads = np.asarray(quads)
    triangles = quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    mesh = mtri.Triangulation(nodes[:, 0], nodes[:, 1], triangles)
    return mesh, np.asarray(cell_ids), quads


def von_mises(stress):
    """Evaluate the 3-D von Mises stress from the recovered nodal tensors."""
    xx, yy, zz = (stress[:, i, i] for i in range(3))
    xy, yz, xz = (stress[:, 0, 1], stress[:, 1, 2], stress[:, 0, 2])
    return np.sqrt(.5 * ((xx - yy)**2 + (yy - zz)**2 + (zz - xx)**2)
                   + 3 * (xy**2 + yz**2 + xz**2))


def nodal_fields(result, prefix):
    displacement = 1000 * as_numpy(result[prefix + "displacement"])
    stress = 1000 * as_numpy(result[prefix + "stress_nodal"])
    return {
        "ux": displacement[:, 0], "uy": displacement[:, 1],
        "mises": von_mises(stress), "peeq": as_numpy(result[prefix + "peeq_nodal"]).reshape(-1),
        "sigma_xx": stress[:, 0, 0], "sigma_yy": stress[:, 1, 1],
        "sigma_zz": stress[:, 2, 2], "sigma_xy": stress[:, 0, 1],
    }


def tick_text(value):
    if value == 0:
        return "0"
    if abs(value) < 1e-4 or abs(value) >= 1e4:
        mantissa, exponent = f"{value:.2e}".split("e")
        return "$" + rf"{float(mantissa):g}\!\times\!10^{{{int(exponent)}}}$"
    return np.format_float_positional(value, precision=3, fractional=False, trim="-")


def colorbar(fig, axis, cmap, norm):
    ticks = np.linspace(norm.vmin, norm.vmax, 3)
    bar = fig.colorbar(ScalarMappable(cmap=cmap, norm=norm), cax=axis,
                       orientation="horizontal", ticks=ticks,
                       format=FuncFormatter(lambda value, _: tick_text(value)))
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=9.5, length=2.4, width=.7, pad=3)


def field_limits(low, high):
    if low == high:
        high = low + max(abs(low), 1.) * 1e-12
    return Normalize(low, high)


def plot_comparison(mesh, fem, prediction, labels, percentages, destination, show):
    # Physical page coordinates keep the two colour bars aligned with each square field.
    size, gap, left = 2.03, .25, 1.13
    width, height = left + 4*size + 3*gap + .10, 7.64
    fig = plt.figure(figsize=(width, height), facecolor="white")
    map_bottoms = (4.80, 2.66, .39)
    colormap, error_map = "jet", "YlOrRd"

    def axes(x, y, w, h):
        return fig.add_axes([x/width, y/height, w/width, h/height])

    for j, label in enumerate(("FEM", "NFEM-EP", "Absolute\ndifference")):
        fig.text((left-.13)/width, (map_bottoms[j]+size/2)/height, label,
                 ha="right", va="center", fontsize=13)

    for col, (key, title) in enumerate(labels):
        x = left + col*(size+gap)
        center = (x+size/2)/width
        reference, predicted = fem[key], prediction[key]
        difference = np.abs(predicted-reference)
        field_scale = field_limits(min(reference.min(), predicted.min()),
                                   max(reference.max(), predicted.max()))
        error_scale = field_limits(0., difference.max())
        fig.text(center, 7.51/height, title, ha="center", va="center", fontsize=15)
        colorbar(fig, axes(x+.16, 7.25, size-.32, .066), colormap, field_scale)
        colorbar(fig, axes(x+.16, .245, size-.32, .066), error_map, error_scale)
        pct = percentages[key]
        label = rf"$E_{{L_2}}={pct:.3f}\%$" if np.isfinite(pct) else r"$E_{L_2}$ undefined"
        fig.text(center, 2.53/height, label, fontsize=11.5, ha="center", va="center")
        for j, values in enumerate((reference, predicted, difference)):
            ax = axes(x, map_bottoms[j], size, size)
            norm, cmap = (error_scale, error_map) if j == 2 else (field_scale, colormap)
            ax.tricontourf(mesh, values, levels=np.linspace(norm.vmin, norm.vmax, 129),
                           norm=norm, cmap=cmap, antialiased=False)
            ax.set(xlim=(mesh.x.min(), mesh.x.max()), ylim=(mesh.y.min(), mesh.y.max()),
                   aspect="equal")
            ax.set_axis_off()
    fig.savefig(destination, dpi=300, bbox_inches="tight", pad_inches=.055)
    if not show:
        plt.close(fig)


def plot_step(result, destination, show=False):
    """Write the two comparison plots. Return unweighted nodal L2 errors in percent."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    base = int(result["connectivity_index_base"]) if "connectivity_index_base" in result else 0
    mesh, _, _ = BuildTopSurfaceTriangulation({
        "Nodes": result["coordinates"], "EleConn": as_numpy(result["connectivity"]) - base})
    fem, prediction = nodal_fields(result, "fem_"), nodal_fields(result, "")
    percentages = {}
    for key, reference in fem.items():
        denominator = np.linalg.norm(reference)
        percentages[key] = (100*np.linalg.norm(prediction[key]-reference)/denominator
                            if denominator > 0 else np.nan)
    primary = [("ux", r"$u_x$ (mm)"), ("uy", r"$u_y$ (mm)"),
               ("mises", "von Mises stress (MPa)"), ("peeq", "PEEQ")]
    stresses = [(f"sigma_{ij}", rf"$\sigma_{{{ij}}}$ (MPa)") for ij in ("xx","yy","zz","xy")]
    with plt.rc_context({"font.family":"serif", "font.serif":["Times New Roman","DejaVu Serif"],
                         "mathtext.fontset":"stix", "axes.unicode_minus":False}):
        plot_comparison(mesh, fem, prediction, primary, percentages, destination/"fields.png", show)
        plot_comparison(mesh, fem, prediction, stresses, percentages, destination/"stress_components.png", show)
        if show:
            plt.show()
    return percentages


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent,
                        help="Run directory containing save_data/; figures are written to results/.")
    args = parser.parse_args()
    field_dir = args.output_dir / "save_data"
    files = sorted(field_dir.glob("step_*_fields.npz"))
    if not files:
        # Previous runs supplied through --output-dir use the original archive names.
        files = sorted(field_dir.glob("NNFEM_Step*_Results.npz"))
    if not files:
        parser.error(f"No field archives found under {args.output_dir/'save_data'}.")
    for file in files:
        with np.load(file) as data:
            plot_step(data, args.output_dir/"results"/f"step_{int(data['step']):02d}")
