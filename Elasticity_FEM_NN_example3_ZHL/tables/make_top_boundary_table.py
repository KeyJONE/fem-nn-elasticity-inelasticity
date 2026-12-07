"""Build Table 4 from the same physical nodal fields as Figures 11 and 12."""
import csv
from pathlib import Path

import numpy as np
from scipy.io import loadmat

root = Path(__file__).resolve().parents[1]
here = root / "tables"
here.mkdir(exist_ok=True)
training = root / "results"
reference = loadmat(root / "data" / "refined_q4_reference.mat")
xy = reference["nodes"]
fem = np.column_stack((reference["displacement"], reference["stressNodal"]))
points = np.column_stack((np.arange(5) / 2, np.ones(5)))
indices = []
for pt in points:
    matched = np.flatnonzero((xy == pt).all(axis=1))
    assert len(matched) == 1
    indices.append(matched[0])
assert np.allclose(fem[indices, :2], reference["topDisplacement"])
values = {"Refined FEM": fem[indices]}
for run, label in [("dfem", "DFEM"), ("femnn", "FEM-NN")]:
    mat = loadmat(training / run / "prediction_15152.mat")
    np.testing.assert_array_equal(mat["node_coord"], xy)
    full = np.column_stack([mat[k] for k in ("displacement", "sigma_x", "sigma_y", "sigma_xy")])
    values[label] = full[indices]
    values[label][values[label] == 0.0] = 0.0
    probes = loadmat(training / run / "top_probes.mat")
    np.testing.assert_allclose(probes["prediction"], values[label], atol=1e-10, rtol=1e-12)
    assert np.isfinite(full).all()
    assert values[label][0, 0] == 0.

variables = ["u", "v", "sigma_xx", "sigma_yy", "sigma_xy"]
math_labels = ["u", "v", r"\sigma_{xx}", r"\sigma_{yy}", r"\sigma_{xy}"]
units = ["m", "m", "Pa", "Pa", "Pa"]
with (here / "Table04_top_boundary.csv").open("w", encoding="utf-8", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["variable", "unit", "method", *[f"x={x:.2f} m, y=1 m" for x, _ in points]])
    for j, variable in enumerate(variables):
        for method, arr in values.items():
            writer.writerow([variable, units[j], method, *[format(v, ".17g") for v in arr[:, j]]])

caption = "Displacements and stresses at five points on the top edge of the beam."
head = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrr@{}}", r"\toprule", r"Variable & Method & Point 1 & Point 2 & Point 3 & Point 4 & Point 5 \\", r" & $x$ (m) & 0.00 & 0.50 & 1.00 & 1.50 & 2.00 \\", r"\midrule"]
for j, variable in enumerate(math_labels):
    if j:
        head.append(r"\addlinespace[3pt]")
    for k, (method, arr) in enumerate(values.items()):
        var = f"${variable}$ ({units[j]})" if k == 0 else ""
        digits = 6 if j < 2 else 3
        nums = [f"${a:.{digits}f}$" for a in arr[:, j]]
        head.append(" & ".join((var, method, *nums)) + r" \\")
head.extend([r"\bottomrule", r"\end{tabular*}"])
notes = r"All five points lie at $y=1$ m in the initial configuration. FEM stresses are recovered nodal values. Neural stresses are obtained by automatic differentiation. Both networks were trained on the same coarse Q4 mesh for 50,000 Adam steps. Point 5 is the corner shared by the loaded top edge and the traction-free right edge."
filename = "Table04_top_boundary"
fragment = [r"\begin{table}[tbp]", r"\centering", r"\caption{" + caption + "}", r"\label{tab:beam-top-boundary}", r"\footnotesize", *head, r"\par\smallskip", r"\parbox{\linewidth}{\footnotesize " + notes + "}", r"\end{table}"]
(here / (filename + ".tex")).write_text("\n".join(fragment) + "\n", encoding="utf-8")
print("Table 4 validated for all 75 values.")
