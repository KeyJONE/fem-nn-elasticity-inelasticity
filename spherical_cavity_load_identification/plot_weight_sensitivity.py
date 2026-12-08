"""Plot load and full-field displacement errors for the five paired observation groups."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, NullLocator
from matplotlib.transforms import Bbox
import numpy as np

from prepare_paired_observations import SWEEP_GROUPS, noise_dir, selected_noise_levels


METHODS = ("FEM-NN", "FE-SOCP")
WEIGHTS = (1, 5, 10, 1000, 3000)
COLORS = ("#00629B", "#AF4A21")
MARKERS = ("o", "s")
LINE_STYLES = ("-", "--")
PANELS = (
    ("absolute_pressure_error_pct", "(a) Identified traction", "Absolute relative error (%)"),
    ("full_displacement_error_L2_pct", "(b) Full-field displacement", r"Relative $L_2$ error (%)"),
)


def paired_sweep(noise):
    """Select the common weights and require identical observations within each group."""
    with (noise_dir(noise) / "per_run_metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if int(r["group"]) in SWEEP_GROUPS
                and int(r["equilibrium_weight"]) in WEIGHTS]
    expected = {(m, w, g) for g in SWEEP_GROUPS for w in WEIGHTS for m in METHODS}
    indexed = {(r["method"], int(r["equilibrium_weight"]), int(r["group"])): r for r in rows}
    if set(indexed) != expected or len(indexed) != len(rows):
        raise ValueError(f"Incomplete or duplicate paired runs at {noise}% noise.")
    if any(float(r["noise_fraction"]) != noise / 100 for r in rows):
        raise ValueError(f"Incorrect noise level in {noise_dir(noise)}.")
    group_signatures = set()
    for group in SWEEP_GROUPS:
        signatures = {indexed[m, w, group]["observations_sha256"] for w in WEIGHTS for m in METHODS}
        if len(signatures) != 1:
            raise ValueError(f"Observation mismatch in group {group}.")
        signature = signatures.pop()
        if len(signature) != 64 or signature in group_signatures:
            raise ValueError(f"Missing or repeated observation signature in group {group}.")
        group_signatures.add(signature)
    return indexed


def plot_sweep(noise):
    indexed = paired_sweep(noise)
    fig, axes = plt.subplots(1, 2, figsize=(6.18, 3.12))
    fig.subplots_adjust(left=0.085, right=0.981, bottom=0.23, top=0.83, wspace=0.31)
    for ax, (field, title, ylabel) in zip(axes, PANELS):
        detail = ax.inset_axes([0.34, 0.61, 0.49, 0.30], zorder=5)
        maximum = 0
        for method, color, marker, style in zip(METHODS, COLORS, MARKERS, LINE_STYLES):
            data = np.array([[float(indexed[method, w, g][field]) for g in SWEEP_GROUPS] for w in WEIGHTS])
            if not np.isfinite(data).all() or data.min() < 0:
                raise ValueError(f"Invalid {field} for {method}.")
            maximum = max(maximum, data.max())
            for view, line_width, marker_size in ((ax, 1.35, 4.2), (detail, 0.95, 2.7)):
                view.fill_between(WEIGHTS, data.min(axis=1), data.max(axis=1), color=color, alpha=0.18, lw=0)
                view.plot(WEIGHTS, data.mean(axis=1), color=color, marker=marker, ls=style, lw=line_width,
                          markersize=marker_size, markerfacecolor="white", markeredgewidth=line_width * 0.78)
        for view in (ax, detail):
            view.set_xscale("log")
            view.set_xlim(0.78, 4200)
            view.xaxis.set_minor_locator(NullLocator())
            view.set_axisbelow(True)
            view.grid(axis="y", color="#D4D9DD", linewidth=0.45)
        detail.set_ylim(0, 5)
        detail.set_yticks((0, 5))
        detail.set_xticks((1, 10, 1000), labels=("1", "10", "1000"))
        detail.tick_params(direction="out", length=2, width=0.55, pad=1.5, labelsize=8)
        detail.set_title("Detail: 0–5%", fontsize=8.5, loc="left", pad=2)
        for spine in detail.spines.values():
            spine.set_color("#75818C")
            spine.set_linewidth(0.6)
        ax.set_xticks(WEIGHTS, labels=[str(w) for w in WEIGHTS])
        ax.tick_params(direction="out", width=0.7, length=3, pad=2.5)
        ax.tick_params(axis="x", labelrotation=35)
        for label in ax.get_xticklabels():
            label.set_ha("right")
            label.set_rotation_mode("anchor")
        ax.set_ylim(-0.023 * maximum, 1.08 * maximum)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(title, loc="left", pad=3.5)
        ax.set_xlabel(r"Equilibrium weight $\omega_{\rm eq}$", labelpad=1.8)
        ax.set_ylabel(ylabel, labelpad=2.0)
    handles = [Line2D([], [], color=c, marker=mk, ls=ls, lw=1.35, markersize=4.2,
                      markerfacecolor="white", markeredgewidth=1.05, label=f"{m} mean")
               for m, c, mk, ls in zip(METHODS, COLORS, MARKERS, LINE_STYLES)]
    handles.append(Patch(facecolor="#75818C", edgecolor="none", alpha=0.26, label="Min–max (5 groups)"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 1), ncol=3,
               frameon=False, handlelength=1.9, columnspacing=1.0, handletextpad=0.5)
    # Use the visible ink so rotated tick labels and the shared legend get the same margin.
    fig.set_dpi(400)
    fig.canvas.draw()
    ink = (np.asarray(fig.canvas.buffer_rgba())[:, :, :3] < 250).any(axis=2)
    rows, cols = np.where(ink)
    bounds = Bbox.from_extents(cols.min(), ink.shape[0] - rows.max() - 1,
                               cols.max() + 1, ink.shape[0] - rows.min())
    crop = bounds.transformed(fig.dpi_scale_trans.inverted()).padded(0.9 / 25.4)
    for extension in ("pdf", "png"):
        path = noise_dir(noise) / f"weight_sensitivity_noise_{noise:02d}pct.{extension}"
        fig.savefig(path, dpi=400, facecolor="white", bbox_inches=crop)
        print(path)
    plt.close(fig)


def main():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 10, "axes.titlesize": 11,
                         "axes.labelsize": 10.5, "legend.fontsize": 10, "pdf.fonttype": 42})
    for noise in selected_noise_levels(__doc__):
        plot_sweep(noise)


if __name__ == "__main__":
    main()
