"""Plot the tensile loading, octant symmetry, and graded Hex8 mesh used in the inversions."""
from pathlib import Path
from itertools import product

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection, LineCollection
from matplotlib.patches import Circle, Patch, Polygon
import numpy as np

from fem_model import octant_mesh

# The cyclic order of each quad follows the Hex8 connectivity used in fem_model.
FACE_IDS = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4],
            [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
EDGE = "#385460"
WALL = "#efae77"
PLANES = ["#d2e7e7", "#aed3d5", "#8fbbc3"]
LOAD = "#98491e"


def exposed_faces(elements):
    faces = elements[:, FACE_IDS].reshape(-1, 4)
    _, first, counts = np.unique(np.sort(faces, axis=1), axis=0,
                                 return_index=True, return_counts=True)
    return faces[first[counts == 1]]


def camera_projection(direction):
    camera = np.array(direction, dtype=float)
    camera /= np.linalg.norm(camera)
    horizontal = np.cross([0., 0., 1.], camera)
    horizontal /= np.linalg.norm(horizontal)
    return camera, np.column_stack((horizontal, np.cross(camera, horizontal)))


def draw_cube_face(ax, projection, axis, value, lo, hi, color):
    corners = [[lo, lo], [hi, lo], [hi, hi], [lo, hi]]
    points = np.insert(np.asarray(corners), axis, value, axis=1)
    ax.add_patch(Polygon(points @ projection, facecolor=color, edgecolor=EDGE,
                         linewidth=1.1, joinstyle="round"))


def draw_tractions(ax, projection, xs, ys, z, dz, zorder=2):
    for x in xs:
        for y in ys:
            tail, head = np.array([[x, y, z], [x, y, z + dz]]) @ projection
            ax.annotate("", xy=head, xytext=tail, zorder=zorder,
                        arrowprops=dict(arrowstyle="-|>", mutation_scale=9, lw=1.1,
                                        color=LOAD, shrinkA=0, shrinkB=0))


def draw_full_cube(ax, a, radius, camera, projection):
    # Outline the complete cube; the dashed edges and transparent faces reveal its interior.
    for axis in range(3):
        other = [i for i in range(3) if i != axis]
        for corner in product((-a, a), repeat=2):
            ends = np.zeros((2, 3))
            ends[:, axis] = [-a, a]
            ends[:, other] = corner
            hidden = np.all(np.asarray(corner)*camera[other] < 0)
            ax.plot(*(ends @ projection).T, color="#96a9af" if hidden else EDGE,
                    lw=.8 if hidden else 1.15, ls=(0, (4, 3)) if hidden else "-")
    # Highlight the retained octant on the top face and show its three interior edges.
    draw_cube_face(ax, projection, 2, a, 0., a, "#dfeded")
    for direction in np.eye(3):
        ax.plot(*(np.array([radius*direction, a*direction]) @ projection).T,
                lw=.85, color="#64868c", ls=(0, (3, 2)))
    for axis in (0, 1):
        pts = np.array([[0., 0., a], [0., 0., 0.], [a, a, 0.]])
        pts[:2, axis] = a
        ax.plot(*(pts @ projection).T, lw=.85, color="#64868c", ls=(0, (3, 2)))
    ax.add_patch(Circle((0, 0), radius, facecolor="#fff5eb", edgecolor=LOAD, linewidth=1.25, zorder=3))
    angle = np.linspace(0, 2*np.pi, 160)
    equator = radius*np.column_stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)))
    ax.plot(*(equator @ projection).T, color=LOAD, lw=.75, ls=(0, (3, 2)), zorder=3)
    # An exterior callout keeps the radius readable at manuscript column width.
    ax.plot([.22*radius, .74*a, 1.51*a], [-.22*radius, -.51*a, -.51*a],
            color=LOAD, lw=.85, zorder=4)
    ax.text(1.53*a, -.51*a, f"$R={radius:.2f}$ m", va="center", fontsize=12)
    # Top and bottom loads have equal amplitude and opposite directions.
    arrow_length = .44*a
    draw_tractions(ax, projection, a*np.array([-.75, -.12, .51]), [-.85*a], a, arrow_length)
    draw_tractions(ax, projection, a*np.array([-.63, 0., .63]), [-a], -a, -arrow_length)
    ends = np.array([[-a, -a, -a], [-a, -a, a]]) @ projection
    for x, y in ends:
        ax.plot([x-.19*a, x-.04*a], [y, y], color=EDGE, lw=.7)
    ends[:, 0] -= .14*a
    ax.annotate("", xy=ends[1], xytext=ends[0],
                arrowprops=dict(arrowstyle="<->", color=EDGE, lw=.8, shrinkA=0, shrinkB=0))
    ax.text(ends[0, 0]-.13*a, ends[:, 1].mean(), f"{2*a:g} m", rotation=90,
            ha="center", va="center", fontsize=12)
    ax.set(xlim=(-1.62*a, 2.18*a), ylim=(-1.79*a, 1.48*a), aspect="equal")
    ax.axis("off")


def draw_octant(ax, a, radius, projection):
    # The outside faces are shown transparently so all three cavity arcs can be seen.
    draw_cube_face(ax, projection, 0, a, 0., a, "#f1f6f5")
    draw_cube_face(ax, projection, 1, a, 0., a, "#e7f0f0")
    draw_cube_face(ax, projection, 2, a, 0., a, "#f0f5f3")
    for direction in np.eye(3):
        ax.plot(*(np.array([radius*direction, a*direction]) @ projection).T,
                color=EDGE, ls=(0, (4, 3)), lw=.95)
    angle = np.linspace(0, np.pi/2, 80)
    arcs = []
    for i, j in [(0, 1), (1, 2), (2, 0)]:
        arc = np.zeros((len(angle), 3))
        arc[:, i], arc[:, j] = radius*np.cos(angle), radius*np.sin(angle)
        arcs.append(arc @ projection)
    ax.add_patch(Polygon(np.vstack(arcs), facecolor="#f8d9ba", edgecolor=LOAD,
                         linewidth=1.2, linestyle=(0, (4, 2)), zorder=3))
    draw_tractions(ax, projection, a*np.array([.17, .48, .80]), a*np.array([.18, .73]), a, .22*a)
    # Put the orientation triad beside the domain, using the same projection as the geometry.
    origin = a*np.array([.78, -.26])
    for index, (name, offset) in enumerate(zip("xyz", [(-5,-4), (5,-3), (3,5)])):
        tip = origin + .27*a * projection[index]
        ax.annotate("", xy=tip, xytext=origin,
                    arrowprops=dict(arrowstyle="-|>", lw=1., mutation_scale=9,
                                    color=EDGE, shrinkA=0, shrinkB=0))
        ax.annotate(f"${name}$", xy=tip, xytext=offset, textcoords="offset points",
                    fontsize=13, ha="center", va="center")
    ax.set(xlim=(-.95*a, .97*a), ylim=(-.525*a, 1.065*a), aspect="equal")
    ax.axis("off")


def plot_mesh():
    a, radius = 1., .30
    divisions, radial_divisions = 7, 12
    xyz, elements = octant_mesh(a, radius, divisions, radial_divisions, 1.14)
    faces = xyz[exposed_faces(elements)]
    symmetry = np.all(faces == 0, axis=1)
    wall = np.all(np.isclose(np.linalg.norm(faces, axis=2), radius), axis=1)
    assert np.all(symmetry.sum(axis=0) == 2 * divisions * radial_divisions)
    assert wall.sum() == 3 * divisions**2
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.65))
    fig.subplots_adjust(left=.046, right=.975, top=.95, bottom=.09, wspace=.15, hspace=.20)
    camera, projection = camera_projection([1.05, -2.8, 1.0])
    draw_full_cube(axes[0, 0], a, radius, camera, projection)
    _, octant_projection = camera_projection([1.3, 3.0, 1.35])
    draw_octant(axes[0, 1], a, radius, octant_projection)
    solid, section = axes[1]
    # Looking into the octant from the cavity side exposes all three symmetry planes.
    camera, projection = camera_projection([-1.5, -2.1, -1.12])
    visible = symmetry.any(axis=1) | wall
    colors = np.repeat(np.array([WALL]), len(faces))
    for axis, color in enumerate(PLANES):
        colors[symmetry[:, axis]] = color
    polys = faces[visible]
    order = np.argsort(polys.mean(axis=1) @ camera)
    projected = polys[order] @ projection
    solid.add_collection(PolyCollection(projected, facecolors=colors[visible][order],
                                         edgecolors=EDGE, linewidths=.48))
    solid.autoscale_view()
    solid.margins(.025)
    solid.set_aspect("equal")
    solid.axis("off")
    solid.legend(handles=[Patch(facecolor=PLANES[0], edgecolor=EDGE, label="Symmetry planes"),
                        Patch(facecolor=WALL, edgecolor=EDGE, label="Cavity wall")],
               loc="upper center", bbox_to_anchor=(.5,-.015), ncol=2, frameon=False,
               fontsize=13.5, columnspacing=.95, handlelength=1.2, handletextpad=.5)
    cut = faces[symmetry[:, 1]][:, :, [0, 2]]
    draw_section(section, cut, radius)
    titles = ["(a)  Full cube with a spherical cavity", "(b)  One-eighth symmetry model",
              f"(c)  Graded octant ({len(elements):,} Hex8)", f"(d)  {radial_divisions} graded layers ($y=0$)"]
    for ax, title in zip(axes.flat, titles):
        box = ax.get_position(original=True)
        fig.text(box.x0, box.y1 + .019, title, ha="left", va="bottom", fontsize=17.5)
    out = Path(__file__).resolve().parent / "results" / "octant_hex8_mesh_1764_graded.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=260, bbox_inches="tight", pad_inches=.075, facecolor="white")
    plt.close(fig)


def draw_section(section, cut, radius):
    section.add_collection(PolyCollection(cut, facecolors=PLANES[0], edgecolors=EDGE,
                                          linewidths=.65))
    segments = np.stack((cut, np.roll(cut, -1, axis=1)), axis=2).reshape(-1, 2, 2)
    inner = np.all(np.isclose(np.linalg.norm(segments, axis=2), radius), axis=1)
    section.add_collection(LineCollection(segments[inner], colors="#b86227", linewidths=1.65))
    section.text(.095, .10, "Void", ha="center", color="#6d4935")
    section.set(xlim=(-.015, 1.015), ylim=(-.015, 1.015), aspect="equal",
                xticks=[0,.25,.5,.75,1], yticks=[0,.25,.5,.75,1])
    section.set_xlabel("x (m)", fontsize=15)
    section.set_ylabel("z (m)", fontsize=15)
    section.tick_params(labelsize=13.5)
    section.spines[["top", "right"]].set_visible(False)


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 12,
                         "axes.titlesize": 14, "axes.titlepad": 8})
    plot_mesh()
