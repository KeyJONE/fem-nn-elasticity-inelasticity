"""Compare signed nondimensional stress divergence using shared linear color scales."""
import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.tri import Triangulation
import numpy as np
from scipy.io import loadmat


WORK = Path(__file__).resolve().parent
mpl.rcParams.update({"font.family":"STIXGeneral", "mathtext.fontset":"stix", "font.size":11,
                     "axes.unicode_minus":True, "pdf.fonttype":42, "savefig.facecolor":"white"})
PALETTE = LinearSegmentedColormap.from_list("signed_divergence", [
    "#17345c", "#34659b", "#70a5c6", "#b2cfe0", "#e8e8e8",
    "#f1c0a5", "#d47c65", "#a83939", "#651626"], N=512)


def q4_cell_collection(vertices, values, norm, palette):
    return PolyCollection(vertices, array=values, cmap=palette, norm=norm,
                          edgecolors="none", linewidths=0, antialiaseds=False, rasterized=True)


def make_page(panels, extent, saturate, mesh_title):
    three_methods = len(panels) == 3
    four_methods = len(panels) == 4
    if three_methods:
        figure_width, figure_height = 10.55, 5.04
        widths, xs, ys = 0.301, (0.052, 0.370, 0.688), (0.545, 0.158)
        row_label_x, colorbar_box = 0.025, [0.287, 0.063, 0.467, 0.022]
    elif four_methods:
        figure_width, figure_height = 13.45, 4.72
        widths, xs, ys = 0.221, (0.054, 0.291, 0.528, 0.765), (0.558, 0.196)
        row_label_x, colorbar_box = 0.032, [0.305, 0.124, 0.41, 0.022]
    else:
        figure_width, figure_height = 7.25, 4.72
        widths, xs, ys = 0.411, (0.090, 0.565), (0.558, 0.196)
        row_label_x, colorbar_box = 0.061, [0.244, 0.124, 0.57, 0.022]
    fig=plt.figure(figsize=(figure_width,figure_height),facecolor="white")
    h=widths*figure_width/figure_height/2
    norm=Normalize(-extent,extent)
    levels=norm.inverse(np.linspace(0,1,161))
    palette=PALETTE.with_extremes(under=PALETTE(0.0),over=PALETTE(1.0)) if saturate else PALETTE
    # Use a single set of true value levels for all nodal contour interpolations.
    fig.suptitle(f"Nondimensional stress divergence · {mesh_title}",
                 y=0.98, fontsize=16 if three_methods else 14)
    for col,(name,m,rms) in enumerate(panels):
        xy=m["xy_m"];q=m["elements"]-1
        cell_means = m.get("element_mean_div_sigma_nd")
        if cell_means is None:
            triangles=np.vstack([q[:,[0,1,2]],q[:,[0,2,3]]])
            tri=Triangulation(xy[:,0],xy[:,1],triangles=triangles)
        else:
            vertices = xy[q]
        fig.text(xs[col]+widths/2, 0.921 if three_methods else 0.928, name,
                 fontsize=15.5 if three_methods else 13, ha="center", va="top")
        for row in range(2):
            ax=fig.add_axes([xs[col],ys[row],widths,h])
            ax.set(xlim=(0,2),ylim=(0,1),aspect="equal");ax.set_axis_off()
            ax.set_rasterization_zorder(1)
            if cell_means is None:
                ax.tricontourf(tri,m["div_sigma_nd"][:,row],levels=levels,norm=norm,cmap=palette,
                               extend="both" if saturate else "neither",antialiased=False,zorder=0)
            else:
                ax.add_collection(q4_cell_collection(vertices, cell_means[:, row], norm, palette))
            value = f"{rms[row]:.3g}" if four_methods else f"{rms[row]:.2f}"
            fig.text(xs[col]+widths/2, ys[row]-.009, f"RMS = {value}",
                     ha="center", va="top", fontsize=12.5 if three_methods else 10)
    for sub,y in zip(["x","y"],ys):
        fig.text(row_label_x, y+h/2, rf"$r_{sub}$", ha="center",
                 va="center", fontsize=20 if three_methods else 17)
    # The scale below the panels is shared by all methods and both components.
    cax=fig.add_axes(colorbar_box)
    sm=mpl.cm.ScalarMappable(norm=norm,cmap=PALETTE)
    ticks=[-extent,-extent/2,0,extent/2,extent]
    cb=fig.colorbar(sm,cax=cax,orientation="horizontal",ticks=ticks,extend="neither")
    cb.ax.set_xticks(ticks,labels=[f"{v:g}".replace("-","−") for v in ticks])
    cb.ax.minorticks_off();cb.outline.set_visible(False)
    cb.ax.tick_params(length=2.8,pad=3.5,labelsize=12.5 if three_methods else 10,width=0.6)
    if not three_methods:
        detail = "Linear scale, saturated at ±1" if saturate else "Full linear scale"
        footer = f"{detail}     ·     Area-weighted RMS at Gauss points"
        if four_methods:
            footer = f"{detail}     ·     Q4 four-point cell means, nodal network fields     ·     Area-weighted RMS at 2 × 2 Gauss points"
        fig.text(0.51 if four_methods else 0.53, 0.023, footer,
                 va="bottom", ha="center", fontsize=10.5)
    return fig


def plot_comparison(femnn, dfem, output_dir):
    meshes = [("refined", "Refined mesh"), ("coarse", "Training mesh")]
    methods = [("FEM-NN", femnn), ("DFEM", dfem)]
    for key, _ in meshes:
        for field in ("xy_m", "elements", "gauss_xy_m", "gauss_weight_m2"):
            np.testing.assert_array_equal(femnn[key][field], dfem[key][field])
    peak = max(np.abs(data[key]["div_sigma_nd"]).max()
               for _, data in methods for key, _ in meshes)
    full_extent = 5 * np.ceil(peak / 5)
    filename = output_dir / "stress_divergence_comparison_linear.pdf"
    with PdfPages(filename, metadata={"Title": "FEM-NN and DFEM nondimensional stress divergence"}) as pdf:
        for extent, saturate in [(1., True), (full_extent, False)]:
            for key, mesh_name in meshes:
                panels = [(name, data[key], data["statistics"][key]["interior"]["rms_xy"])
                          for name, data in methods]
                mesh_title = f"{mesh_name} ({len(femnn[key]['xy_m']):,} nodes)"
                fig = make_page(panels, extent, saturate, mesh_title)
                pdf.savefig(fig, dpi=420)
                if key == "refined" and saturate:
                    fig.savefig(filename.with_suffix(".png"), dpi=245)
                plt.close(fig)


def plot_refined_comparison(femnn, dfem, output_dir, pinn=None):
    mesh = femnn["refined"]
    reference = loadmat(WORK.parent / "data/refined_q4_reference.mat", variable_names=["nodes", "elements"])
    np.testing.assert_array_equal(mesh["xy_m"], reference["nodes"])
    np.testing.assert_array_equal(mesh["elements"], reference["elements"])
    q4 = loadmat(WORK / "q4_refined_stress_divergence.mat", simplify_cells=True)
    assert q4["gauss_weight_m2"].shape == (len(mesh["elements"]), 4)
    np.testing.assert_allclose(q4["gauss_weight_m2"].sum(axis=1),
                               mesh["gauss_weight_m2"].reshape(9, -1).sum(axis=0), rtol=1e-12, atol=2e-16)
    q4_panel = {"xy_m": mesh["xy_m"], "elements": mesh["elements"],
                "element_mean_div_sigma_nd": q4["element_mean_div_sigma_nd"]}
    methods = [("FEM-NN", femnn), ("DFEM", dfem)]
    if pinn is not None:
        methods.append(("PINN", pinn))
    for _, data in methods[1:]:
        for field in ("xy_m", "elements", "gauss_xy_m", "gauss_weight_m2"):
            np.testing.assert_array_equal(mesh[field], data["refined"][field])
    panels = [("Q4 FEM (recovered stress)", q4_panel, q4["rms_xy"])]
    panels.extend((name, data["refined"], data["statistics"]["checks"]["fine_2x2_gauss_rms_xy"])
                  for name, data in methods)
    title = f"Refined mesh ({len(femnn['refined']['xy_m']):,} nodes)"
    fig = make_page(panels, 1., True, title)
    if pinn is None:
        filename = output_dir / "stress_divergence_three_methods_linear.pdf"
        pdf_title, png_dpi = "Stress divergence for Q4 FEM, FEM-NN and DFEM", 420
    else:
        filename = output_dir / "stress_divergence_four_methods_linear.pdf"
        pdf_title, png_dpi = "Stress divergence for Q4 FEM, FEM-NN, DFEM and PINN", 245
    fig.savefig(filename, dpi=420, metadata={"Title": pdf_title})
    fig.savefig(filename.with_suffix(".png"), dpi=png_dpi)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=WORK / "stress_divergence_nd.mat")
    parser.add_argument("--output-dir", type=Path, default=WORK)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--compare", action="store_true",
                       help="Compare FEM-NN and DFEM using shared linear color limits on each mesh (default)")
    group.add_argument("--compare-pinn", action="store_true",
                       help="Compare Q4 FEM, FEM-NN, DFEM and PINN on the refined mesh using a shared linear scale")
    group.add_argument("--compare-q4", action="store_true",
                       help="Compare Q4 FEM, FEM-NN and DFEM on the refined mesh using a shared linear scale")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = loadmat(args.data, simplify_cells=True)
    dfem = loadmat(WORK / "dfem_stress_divergence_nd.mat", simplify_cells=True)
    if args.compare_q4:
        plot_refined_comparison(data, dfem, args.output_dir)
    elif args.compare_pinn:
        pinn = loadmat(WORK / "pinn_stress_divergence_nd.mat", simplify_cells=True)
        plot_refined_comparison(data, dfem, args.output_dir, pinn)
    else:
        plot_comparison(data, dfem, args.output_dir)
