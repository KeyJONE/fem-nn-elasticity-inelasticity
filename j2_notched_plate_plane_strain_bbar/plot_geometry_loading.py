"""Plot the B-bar plate mesh, displacement boundary conditions, and loading history."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import Polygon
import numpy as np

from abaqus_mesh import setup_domain
from plot_nodal_fields import BuildTopSurfaceTriangulation


ROOT = Path(__file__).resolve().parent
EDGE = "#344f58"
LOAD = "#a64c27"
CONSTRAINT = "#1c7372"


def draw_support(ax, tip, normal):
    tip, normal = np.asarray(tip), np.asarray(normal)
    tangent = np.array([-normal[1], normal[0]])
    center = tip + 14 * normal
    ax.add_patch(Polygon([tip, center - 6*tangent, center + 6*tangent],
                         facecolor="white", edgecolor=CONSTRAINT, lw=1))
    base = center + 4*normal
    ax.plot(*(np.array([base - 8*tangent, base + 8*tangent]).T), color=CONSTRAINT, lw=1)


def geometry(ax, domain):
    _, _, quads = BuildTopSurfaceTriangulation(domain)
    xy = domain["Nodes"].numpy()[:, :2] * 1000
    width, height = xy.max(axis=0)
    polygons = xy[quads]
    ax.add_collection(PolyCollection(polygons, facecolors="#e0eceb", edgecolors="none"))
    edges = np.stack([quads, np.roll(quads, -1, axis=1)], axis=-1).reshape(-1, 2)
    unique, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    ax.add_collection(LineCollection(xy[unique[counts == 2]], colors="#789498", linewidths=.27))
    ax.add_collection(LineCollection(xy[unique[counts == 1]], colors=EDGE, linewidths=1.3))
    left = xy[np.isclose(xy[:, 0], 0), 1].min()
    bottom = xy[np.isclose(xy[:, 1], 0), 0].min()
    for y in np.linspace(left+28, height-28, 3):
        draw_support(ax, (0, y), (-1, 0))
    for x in np.linspace(bottom+28, width-28, 3):
        draw_support(ax, (x, 0), (0, -1))
    ax.text(-34, (left+height)/2, "$u=0$", ha="right", va="center", color=CONSTRAINT)
    ax.text((bottom+width)/2, -36, "$v=0$", ha="center", va="top", color=CONSTRAINT)
    ax.plot([0, width], [height, height], color=LOAD, lw=1.7)
    for x in np.linspace(30, width-30, 5):
        ax.annotate("", (x, height+47), (x, height+3), arrowprops=dict(
            arrowstyle="<->", lw=.95, color=LOAD, mutation_scale=8, shrinkA=0, shrinkB=0))
    ax.text(width/2, height+57, r"$v=\bar{v}$", ha="center", color=LOAD)

    # The circular hole is centered at the intersection of the symmetry axes.
    radius = np.linalg.norm(xy[np.unique(quads)],axis=1).min()
    angle = np.deg2rad(34)
    end = radius*np.array([np.cos(angle), np.sin(angle)])
    ax.annotate("", end, (0, 0), arrowprops=dict(arrowstyle="->", color=EDGE, lw=.9,
                                                 shrinkA=0, shrinkB=0, mutation_scale=9))
    ax.text(.48*end[0]-3, .48*end[1]+12, f"$R={radius:.0f}$ mm", ha="center",
            rotation=np.rad2deg(angle), rotation_mode="anchor", fontsize=11)
    for y in (0, height):
        ax.plot([width+5, width+38], [y,y], color=EDGE, lw=.7)
    ax.annotate("", (width+30,height), (width+30,0), arrowprops=dict(
        arrowstyle="<->", lw=.8, color=EDGE, shrinkA=0, shrinkB=0))
    ax.text(width+41, height/2, f"{height:.0f} mm", rotation=90, va="center", fontsize=11)
    for x in (0, width):
        ax.plot([x,x], [-62,-86], color=EDGE, lw=.7)
    ax.annotate("", (width,-78), (0,-78), arrowprops=dict(
        arrowstyle="<->", lw=.8, color=EDGE, shrinkA=0, shrinkB=0))
    ax.text(width/2,-89, f"{width:.0f} mm", ha="center", va="top", fontsize=11)
    ax.set(xlim=(-118,width+73), ylim=(-123,height+88), aspect="equal")
    ax.axis("off")


def main():
    plt.rcParams.update({"font.family":"serif", "font.serif":["STIXGeneral","DejaVu Serif"],
                         "font.size":13, "mathtext.fontset":"stix"})
    domain = setup_domain(str(ROOT / "data" / "notched_plate"), [0.5, 0.5, 1.0])
    v = [0.]
    for step in (1, 2, 3):
        with np.load(ROOT / "save_data" / f"step_{step:02d}_fields.npz") as data:
            v.append(float(data["applied_displacement"].item()) * 1000)

    fig = plt.figure(figsize=(9.8,4.8))
    panel = fig.add_axes([.015, .017, .51, .87])
    geometry(panel, domain)
    path = fig.add_axes([.636, .198, .322, .559])
    path.axhline(0, color="#b4c3c4", ls="--", lw=.8)
    path.plot(range(4), v, color=LOAD, lw=1.9, marker="o", ms=6, mec=LOAD, mfc="white", mew=1.6)
    path.set(xlim=(-.12,3.12), xticks=range(4), xlabel="Load step",
             ylabel=r"Prescribed displacement $\bar{v}$ (mm)", yticks=[-10,-5,0,5,10], ylim=(-11.3,11.3))
    path.spines[["top","right"]].set_visible(False)
    path.tick_params(direction="out", length=4, pad=5)
    fig.text(.025,.96,"(a)  Plane-strain mesh and constraints", fontsize=15, va="top")
    fig.text(.565,.96,"(b)  Cyclic displacement history", fontsize=15, va="top")
    fig.savefig(ROOT / "data" / "notched_plate_geometry_loading.png", dpi=260,
                bbox_inches="tight", pad_inches=.07, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
