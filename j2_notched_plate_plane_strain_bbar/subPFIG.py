"""
@author: Zilong Zhang
2026.08.26
Plotting
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.collections import LineCollection
from scipy.spatial import cKDTree

from readinp_3D import setup_domain

# Visualization
def BuildTopSurfaceTriangulation(domain):
    """Build the actual top-surface mesh without filling the hole."""
    nodes = domain["Nodes"].cpu().numpy()
    connectivity = domain["EleConn"].cpu().numpy()
    z_max = np.max(nodes[:, 2])
    z_tolerance = max(np.ptp(nodes[:, 2]) * 1.0e-8, 1.0e-12)

    triangles = []
    top_quads = []
    top_cell_ids = []
    for cell_id, cell_nodes in enumerate(connectivity):
        top_nodes = cell_nodes[
            np.abs(nodes[cell_nodes, 2] - z_max) <= z_tolerance]
        if len(top_nodes) != 4:
            continue
        xy = nodes[top_nodes, :2]
        centre = np.mean(xy, axis=0)
        angles = np.arctan2(xy[:, 1] - centre[1], xy[:, 0] - centre[0])
        ordered = top_nodes[np.argsort(angles)]
        top_quads.append(ordered)
        triangles.append([ordered[0], ordered[1], ordered[2]])
        triangles.append([ordered[0], ordered[2], ordered[3]])
        top_cell_ids.append(cell_id)

    if not triangles:
        raise ValueError("No quadrilateral faces were found on the mesh top")

    triangulation = mtri.Triangulation(nodes[:, 0], nodes[:, 1], np.asarray(triangles, dtype=np.int64))

    return triangulation, np.asarray(top_cell_ids, dtype=np.int64), np.asarray(top_quads, dtype=np.int64)


def PlotFEMMesh(domain):
    """Create the top-surface finite-element mesh figure."""
    _, _, top_quads = BuildTopSurfaceTriangulation(domain)
    nodes = domain["Nodes"].cpu().numpy()
    quad_lines = [
        np.vstack((nodes[quad, :2], nodes[quad[0], :2]))
        for quad in top_quads
    ]

    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    ax.add_collection(LineCollection(
        quad_lines, color="black", linewidth=0.25))
    ax.autoscale()
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(
        "Plate with hole finite-element mesh\n"
        + str(domain["nN"]) + " nodes, "
        + str(domain["nE"]) + " elements")
    return fig


def VonMisesStress(stress):
    """Calculate element von Mises stress from a 3-D stress tensor."""
    s11 = stress[:, 0, 0]
    s22 = stress[:, 1, 1]
    s33 = stress[:, 2, 2]
    s12 = stress[:, 0, 1]
    s23 = stress[:, 1, 2]
    s13 = stress[:, 0, 2]
    return np.sqrt(0.5 * ((s11 - s22) ** 2 + (s22 - s33) ** 2 + (s33 - s11) ** 2 + 6.0 * (s12 ** 2 + s23 ** 2 + s13 ** 2)))


def PlotFinalSolution(domain, result):
    """Create Ux, Uy and von Mises figures directly from memory."""
    triangulation, _, _ = BuildTopSurfaceTriangulation(domain)
    surface_node_ids = np.unique(triangulation.triangles)
    displacement = result["displacement"].cpu().numpy()
    # Mises is calculated from the extrapolated, volume-averaged NODE stress
    # tensor. Displacements remain the original network nodal values.
    mises = result["mises_nodal"].detach().cpu().numpy()

    fields = [
        ("Ux", "point", displacement[:, 0]),
        ("Uy", "point", displacement[:, 1]),
        ("Mises", "recovered", mises),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)

    for ax, (field_name, location, values) in zip(axes, fields):
        visible_values = values[surface_node_ids]

        color_min = float(np.min(visible_values))
        color_max = float(np.max(visible_values))
        if np.isclose(color_min, color_max, rtol=1.0e-10, atol=1.0e-12):
            padding = max(abs(color_min) * 1.0e-6, 1.0e-12)
            plot_min = color_min - padding
            plot_max = color_max + padding
            color_ticks = [color_min]
        else:
            plot_min = color_min
            plot_max = color_max
            color_ticks = np.linspace(color_min, color_max, 8)

        if location == "point":
            contour = ax.tricontourf(
                triangulation, values,
                levels=np.linspace(plot_min, plot_max, 31), cmap="jet")
        else:
            # Interpolate recovered vertex colours, as in MATLAB patch's
            # FaceColor='interp', using the existing hole-preserving surface.
            contour = ax.tripcolor(
                triangulation, values,
                shading="gouraud", cmap="jet",
                vmin=plot_min, vmax=plot_max)

        fig.colorbar(
            contour, ax=ax, shrink=0.86, ticks=color_ticks)
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(field_name + " - NN-FEM")

    fig.suptitle("Plate with hole, Step " + str(result["step"])
                 + ", applied displacement = " + str(result["applied_displacement"]))
    return fig


def PlotEquivalentPlasticStrain(
        domain, result, output_file, method_label="NN-FEM"):
    """Plot the physical equivalent plastic strain (PEEQ) field."""
    triangulation, _, _ = BuildTopSurfaceTriangulation(domain)
    surface_node_ids = np.unique(triangulation.triangles)
    # Apply the same GP extrapolation/shared-node volume average to the PEEQ
    # image. Only the plotting field changes; its labels and GP state do not.
    peeq = np.asarray(
        result["peeq_nodal"].detach().cpu().numpy(), dtype=float).reshape(-1)
    if peeq.size != domain["nN"]:
        raise ValueError(
            "PEEQ must contain one value per node; got "
            + str(peeq.size) + " values for " + str(domain["nN"])
            + " nodes")

    surface_values = peeq[surface_node_ids]
    if not np.all(np.isfinite(surface_values)):
        raise ValueError("PEEQ contains non-finite values")

    color_min = float(np.min(surface_values))
    color_max = float(np.max(surface_values))
    if np.isclose(
            color_min, color_max, rtol=1.0e-10, atol=1.0e-12):
        padding = max(abs(color_min) * 1.0e-6, 1.0e-12)
        plot_min = color_min - padding
        plot_max = color_max + padding
        color_ticks = [color_min]
    else:
        plot_min = color_min
        plot_max = color_max
        color_ticks = np.linspace(color_min, color_max, 8)

    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    contour = ax.tripcolor(
        triangulation, peeq,
        shading="gouraud", cmap="jet", vmin=plot_min, vmax=plot_max)
    colorbar = fig.colorbar(
        contour, ax=ax, shrink=0.86, ticks=color_ticks)
    colorbar.set_label("Equivalent plastic strain (PEEQ)")
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Equivalent plastic strain (PEEQ) - " + method_label)
    fig.suptitle(
        "Plate with hole, Step " + str(result["step"]) + ", applied displacement = "
        + str(result["applied_displacement"]))
    fig.savefig(output_file, dpi=300, bbox_inches="tight")
    print("Saved equivalent-plastic-strain plot to " + output_file)
    return fig


def ProjectAbaqusCellFields(source_domain, target_domain, source_fields):
    """Project Abaqus cell fields by normalized-coordinate IDW mapping."""
    source_nodes = source_domain["Nodes"].detach().cpu().numpy()
    target_nodes = target_domain["Nodes"].detach().cpu().numpy()
    source_connectivity = (
        source_domain["EleConn"].detach().cpu().numpy())
    target_connectivity = (
        target_domain["EleConn"].detach().cpu().numpy())

    source_minimum = np.min(source_nodes, axis=0)
    target_minimum = np.min(target_nodes, axis=0)
    source_span = np.ptp(source_nodes, axis=0)
    target_span = np.ptp(target_nodes, axis=0)
    source_span[source_span <= 1.0e-14] = 1.0
    target_span[target_span <= 1.0e-14] = 1.0

    source_centres = np.mean(
        source_nodes[source_connectivity], axis=1)
    target_centres = np.mean(
        target_nodes[target_connectivity], axis=1)
    source_centres = (
        (source_centres - source_minimum) / source_span)
    target_centres = (
        (target_centres - target_minimum) / target_span)

    neighbour_count = min(8, source_centres.shape[0])
    tree = cKDTree(source_centres)
    distances, indices = tree.query(
        target_centres, k=neighbour_count)
    if neighbour_count == 1:
        distances = distances[:, None]
        indices = indices[:, None]

    exact_match = distances[:, 0] <= 1.0e-12
    safe_distances = np.maximum(distances, 1.0e-12)
    weights = 1.0 / safe_distances ** 2
    weights /= np.sum(weights, axis=1, keepdims=True)
    weights[exact_match, :] = 0.0
    weights[exact_match, 0] = 1.0

    return np.stack([
        np.sum(field[indices] * weights, axis=1)
        for field in source_fields
    ])


def ProjectAbaqusPointFields(source_domain, target_domain, source_fields):
    """Project Abaqus nodal fields by normalized-coordinate IDW mapping."""
    source_nodes = source_domain["Nodes"].detach().cpu().numpy()
    target_nodes = target_domain["Nodes"].detach().cpu().numpy()
    source_minimum = np.min(source_nodes, axis=0)
    target_minimum = np.min(target_nodes, axis=0)
    source_span = np.ptp(source_nodes, axis=0)
    target_span = np.ptp(target_nodes, axis=0)
    source_span[source_span <= 1.0e-14] = 1.0
    target_span[target_span <= 1.0e-14] = 1.0
    source_normalized = (
        (source_nodes - source_minimum) / source_span)
    target_normalized = (
        (target_nodes - target_minimum) / target_span)

    neighbour_count = min(8, source_normalized.shape[0])
    tree = cKDTree(source_normalized)
    distances, indices = tree.query(
        target_normalized, k=neighbour_count)
    if neighbour_count == 1:
        distances = distances[:, None]
        indices = indices[:, None]

    exact_match = distances[:, 0] <= 1.0e-12
    safe_distances = np.maximum(distances, 1.0e-12)
    weights = 1.0 / safe_distances ** 2
    weights /= np.sum(weights, axis=1, keepdims=True)
    weights[exact_match, :] = 0.0
    weights[exact_match, 0] = 1.0

    return np.stack([
        np.sum(field[indices] * weights, axis=1)
        for field in source_fields
    ])


def LoadAbaqusSolutionFields(
        abaqus_file, step_index, domain, abaqus_mesh_file=None):
    """Load/project legacy Abaqus Ux, Uy, Uz, PEEQ and Mises fields."""
    abaqus = np.load(abaqus_file)
    if (abaqus.ndim != 3 or abaqus.shape[0] < 5
            or step_index < 0 or step_index >= abaqus.shape[1]):
        raise ValueError(
            "Abaqus result must contain Ux, Uy, Uz, PEEQ and Mises for "
            "the requested load step")

    active_size = max(domain["nN"], domain["nE"])
    if abaqus.shape[2] == active_size:
        return (
            np.asarray(abaqus[:3, step_index, :domain["nN"]], dtype=float),
            np.asarray(abaqus[3:5, step_index, :domain["nE"]], dtype=float))

    if abaqus_mesh_file is None:
        raise ValueError(
            "Abaqus result dimensions differ from the active mesh and no "
            "Abaqus source mesh was supplied")

    reference_domain = setup_domain(abaqus_mesh_file, [1.0, 1.0, 1.0])
    reference_size = max(
        reference_domain["nN"], reference_domain["nE"])
    if abaqus.shape[2] < reference_size:
        raise ValueError(
            "Abaqus result dimensions do not match its source mesh")

    print(
        "Projecting Abaqus solution from "
        + str(reference_domain["nN"]) + " nodes / "
        + str(reference_domain["nE"]) + " elements to "
        + str(domain["nN"]) + " nodes / "
        + str(domain["nE"]) + " elements")
    point_fields = ProjectAbaqusPointFields(
        reference_domain, domain,
        abaqus[:3, step_index, :reference_domain["nN"]])
    cell_fields = ProjectAbaqusCellFields(
        reference_domain, domain,
        abaqus[3:5, step_index, :reference_domain["nE"]])
    return point_fields, cell_fields


def PlotSolutionAbaqusComparison(
        domain, result, abaqus_file, output_file,
        method_label="NN-FEM", abaqus_mesh_file=None):
    """Plot Ux, Uy and Mises in the reference 3-by-3 comparison layout."""
    triangulation, top_cell_ids, _ = BuildTopSurfaceTriangulation(domain)
    surface_node_ids = np.unique(triangulation.triangles)
    displacement = result["displacement"].detach().cpu().numpy()
    if "mises" in result:
        mises = result["mises"].detach().cpu().numpy()
    else:
        mises = VonMisesStress(result["stress"].detach().cpu().numpy())
    abaqus_points, abaqus_cells = LoadAbaqusSolutionFields(
        abaqus_file, int(result["step"]) - 1, domain,
        abaqus_mesh_file=abaqus_mesh_file)

    fields = [
        ("Ux", "point", displacement[:, 0], abaqus_points[0]),
        ("Uy", "point", displacement[:, 1], abaqus_points[1]),
        ("Mises", "cell", mises, abaqus_cells[1]),
    ]
    column_titles = [method_label, "Abaqus FEM", "Absolute error"]
    fig, axes = plt.subplots(
        3, 3, figsize=(15, 12), constrained_layout=True)

    for row, (field_name, location, solver_values, abaqus_values) in enumerate(fields):
        plot_data = [
            solver_values,
            abaqus_values,
            np.abs(solver_values - abaqus_values),
        ]
        for column, values in enumerate(plot_data):
            ax = axes[row, column]
            if location == "cell":
                visible_values = values[top_cell_ids]
                face_values = np.repeat(visible_values, 2)
            else:
                visible_values = values[surface_node_ids]
                face_values = None

            color_min = float(np.min(visible_values))
            color_max = float(np.max(visible_values))
            if np.isclose(
                    color_min, color_max, rtol=1.0e-10, atol=1.0e-12):
                padding = max(abs(color_min) * 1.0e-6, 1.0e-12)
                plot_min = color_min - padding
                plot_max = color_max + padding
                color_ticks = [color_min]
            else:
                plot_min = color_min
                plot_max = color_max
                color_ticks = np.linspace(color_min, color_max, 8)

            if location == "cell":
                contour = ax.tripcolor(
                    triangulation, facecolors=face_values,
                    shading="flat", cmap="jet",
                    vmin=plot_min, vmax=plot_max)
            else:
                contour = ax.tricontourf(
                    triangulation, values,
                    levels=np.linspace(plot_min, plot_max, 31), cmap="jet")

            fig.colorbar(
                contour, ax=ax, shrink=0.86, ticks=color_ticks)
            ax.set_aspect("equal")
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_title(field_name + " - " + column_titles[column])

    fig.suptitle(
        "Plate with hole, Step " + str(result["step"]) + ", applied displacement = "
        + str(result["applied_displacement"]))
    fig.savefig(output_file, dpi=300, bbox_inches="tight")
    print("Saved reference-style 3-by-3 comparison to " + output_file)
    return fig


def LoadAbaqusStressComponents(
        abaqus_stress_file, step_index, domain,
        abaqus_mesh_file=None):
    """Load Abaqus S11, S22 and S12 values for one load step.

    Supported NumPy layouts are ``(3, n_steps, n_elements)`` and
    ``(3, n_elements)`` with component order ``[S11, S22, S12]``.  An
    augmented legacy result with layout ``(>=8, n_steps, n_values)`` is also
    accepted and reads the three stress components from channels 5, 6 and 7.
    """
    abaqus = np.load(abaqus_stress_file)

    if abaqus.ndim == 2 and abaqus.shape[0] == 3:
        stress_components = abaqus
    elif abaqus.ndim == 3 and abaqus.shape[0] == 3:
        if step_index < 0 or step_index >= abaqus.shape[1]:
            raise ValueError(
                "Abaqus stress step index is out of range: "
                + str(step_index))
        stress_components = abaqus[:, step_index, :]
    elif abaqus.ndim == 3 and abaqus.shape[0] >= 8:
        if step_index < 0 or step_index >= abaqus.shape[1]:
            raise ValueError(
                "Abaqus stress step index is out of range: "
                + str(step_index))
        stress_components = abaqus[5:8, step_index, :]
    else:
        raise ValueError(
            "Abaqus stress result must have shape (3, n_steps, n_elements), "
            "(3, n_elements), or an augmented legacy layout with at least "
            "8 channels")

    stress_components = np.asarray(stress_components, dtype=float)
    if not np.all(np.isfinite(stress_components)):
        raise ValueError("Abaqus stress result contains non-finite values")

    if stress_components.shape[1] == domain["nE"]:
        return stress_components

    if abaqus_mesh_file is None:
        raise ValueError(
            "Abaqus stress result has "
            + str(stress_components.shape[1]) + " values, but the active "
            + "mesh has " + str(domain["nE"])
            + " elements and no Abaqus source mesh was supplied")

    reference_domain = setup_domain(abaqus_mesh_file, [1.0, 1.0, 1.0])
    if stress_components.shape[1] < reference_domain["nE"]:
        raise ValueError(
            "Abaqus stress result has "
            + str(stress_components.shape[1]) + " values, but its source "
            + "mesh has " + str(reference_domain["nE"]) + " elements")

    print(
        "Projecting Abaqus stress from "
        + str(reference_domain["nE"]) + " to "
        + str(domain["nE"]) + " elements")
    return ProjectAbaqusCellFields(
        reference_domain, domain,
        stress_components[:, :reference_domain["nE"]])


def PlotStressComponents(
        domain, result, output_file, method_label="NN-FEM"):
    """Plot the solver sigma_x, sigma_y and sigma_xy fields in one row."""
    triangulation, _, _ = BuildTopSurfaceTriangulation(domain)
    surface_node_ids = np.unique(triangulation.triangles)
    # Plot recovered nodal components rather than constant element averages.
    # Preserve the existing variables, annotations, colour map and filenames.
    stress = result["stress_nodal"].detach().cpu().numpy()
    fields = [
        (r"$\sigma_x$", stress[:, 0, 0]),
        (r"$\sigma_y$", stress[:, 1, 1]),
        (r"$\sigma_{xy}$", stress[:, 0, 1]),
    ]
    fig, axes = plt.subplots(
        1, 3, figsize=(15, 4.8), constrained_layout=True)

    for ax, (field_label, values) in zip(axes, fields):
        surface_values = values[surface_node_ids]
        color_min = float(np.min(surface_values))
        color_max = float(np.max(surface_values))

        if np.isclose(
                color_min, color_max, rtol=1.0e-10, atol=1.0e-12):
            padding = max(abs(color_min) * 1.0e-6, 1.0e-12)
            plot_min = color_min - padding
            plot_max = color_max + padding
            color_ticks = [color_min]
        else:
            plot_min = color_min
            plot_max = color_max
            color_ticks = np.linspace(color_min, color_max, 8)

        contour = ax.tripcolor(
            triangulation, values,
            shading="gouraud", cmap="jet",
            vmin=plot_min, vmax=plot_max)
        colorbar = fig.colorbar(
            contour, ax=ax, shrink=0.86, ticks=color_ticks)
        colorbar.set_label("Stress")
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(field_label + " - " + method_label)

    fig.suptitle(
        "Plate with hole stress components, Step " + str(result["step"])
        + ", applied displacement = "
        + str(result["applied_displacement"]))
    fig.savefig(output_file, dpi=300, bbox_inches="tight")
    print("Saved stress-component plot to " + output_file)
    return fig


def PlotStressAbaqusComparison(
        domain, result, abaqus_stress_file, output_file,
        method_label="NN-FEM", abaqus_mesh_file=None):
    """Plot sigma_x, sigma_y and sigma_xy against Abaqus in a 3-by-3 grid."""
    triangulation, top_cell_ids, _ = BuildTopSurfaceTriangulation(domain)
    stress = result["stress"].detach().cpu().numpy()
    solver_stress = np.stack((
        stress[:, 0, 0], stress[:, 1, 1], stress[:, 0, 1]))
    abaqus_stress = LoadAbaqusStressComponents(
        abaqus_stress_file, int(result["step"]) - 1, domain,
        abaqus_mesh_file=abaqus_mesh_file)

    fields = [
        (r"$\sigma_x$", solver_stress[0], abaqus_stress[0]),
        (r"$\sigma_y$", solver_stress[1], abaqus_stress[1]),
        (r"$\sigma_{xy}$", solver_stress[2], abaqus_stress[2]),
    ]
    column_titles = [method_label, "Abaqus FEM", "Absolute error"]
    fig, axes = plt.subplots(
        3, 3, figsize=(15, 12), constrained_layout=True)

    for row, (field_label, solver_values, abaqus_values) in enumerate(fields):
        plot_data = [
            solver_values,
            abaqus_values,
            np.abs(solver_values - abaqus_values),
        ]
        for column, values in enumerate(plot_data):
            ax = axes[row, column]
            surface_values = values[top_cell_ids]
            face_values = np.repeat(surface_values, 2)
            color_min = float(np.min(surface_values))
            color_max = float(np.max(surface_values))

            if np.isclose(
                    color_min, color_max, rtol=1.0e-10, atol=1.0e-12):
                padding = max(abs(color_min) * 1.0e-6, 1.0e-12)
                plot_min = color_min - padding
                plot_max = color_max + padding
                color_ticks = [color_min]
            else:
                plot_min = color_min
                plot_max = color_max
                color_ticks = np.linspace(color_min, color_max, 8)

            contour = ax.tripcolor(
                triangulation, facecolors=face_values,
                shading="flat", cmap="jet",
                vmin=plot_min, vmax=plot_max)
            colorbar = fig.colorbar(
                contour, ax=ax, shrink=0.86, ticks=color_ticks)
            colorbar.set_label("Stress")
            ax.set_aspect("equal")
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_title(field_label + " - " + column_titles[column])

    fig.suptitle(
        "Plate with hole stress comparison, applied displacement = "
        + str(result["applied_displacement"]))
    fig.savefig(output_file, dpi=300, bbox_inches="tight")
    print("Saved 3-by-3 Abaqus stress comparison to " + output_file)
    return fig
