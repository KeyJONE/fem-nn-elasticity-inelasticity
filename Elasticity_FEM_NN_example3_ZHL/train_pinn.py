"""Strong-form PINN for the nondimensional, plane-stress perforated beam."""
import argparse
import csv
import hashlib
import time
from pathlib import Path

import numpy as np
from scipy.io import loadmat
import torch

from model import DisplacementNet

ROOT = Path(__file__).resolve().parent
OBJECTIVE = "strong_form_equilibrium"
TERM_NAMES = ("pde", "top", "right", "hole", "left")


def collocation(device):
    xy = loadmat(ROOT / "data/coarse_system.mat", variable_names=["node_coord"])["node_coord"]
    x, y = xy.T
    left, right = x == 0, x == 2
    bottom, top = y == 0, y == 1
    corner = (left | right) & (top | bottom)
    radial = xy - np.array([0.5, 0.5])
    radius = np.linalg.norm(radial, axis=1)
    hole = np.abs(radius - 0.1) < 1e-6
    inside = ~(left | right | bottom | top | hole)
    groups = [inside, top & ~corner, right & ~corner, hole, left & ~corner]
    counts = [int(mask.sum()) for mask in groups]
    assert sum(counts) + int((bottom & ~corner).sum()) + int(corner.sum()) == len(xy)
    coords = np.concatenate([xy[mask] for mask in groups]) / 2.0
    points = torch.as_tensor(coords, dtype=torch.float64, device=device).requires_grad_(True)
    # The outward normal of the solid points into the hole.
    normal = torch.as_tensor(-radial[hole] / radius[hole, None], dtype=torch.float64, device=device)
    return points, counts, normal


def loss_components(model, points, counts, hole_normal):
    def grad(z):
        return torch.autograd.grad(z.sum(), points, create_graph=True)[0]

    uv = model.displacement_nd(points)
    du, dv = grad(uv[:, 0]), grad(uv[:, 1])
    nu = model.config["poisson_ratio"]
    c = 1.0 / (1.0 - nu**2)
    sxx = c * (du[:, 0] + nu * dv[:, 1])
    syy = c * (dv[:, 1] + nu * du[:, 0])
    sxy = (du[:, 1] + dv[:, 0]) / (2.0 * (1.0 + nu))
    n = counts[0]
    gx, gy, gxy = grad(sxx[:n])[:n], grad(syy[:n])[:n], grad(sxy[:n])[:n]
    pde = torch.stack((gx[:, 0] + gxy[:, 1], gxy[:, 0] + gy[:, 1]), dim=1)
    stress = torch.stack((sxx, syy, sxy), dim=1)
    _, top, right, hole, left = torch.split(stress, counts)
    # t_x/P_ref = -10*x/20 = -xbar on the top. Only t_y is prescribed on the left.
    top_res = torch.stack((top[:, 2] + points[n:n + counts[1], 0], top[:, 1]), dim=1)
    nx, ny = hole_normal.T
    hole_res = torch.stack((hole[:, 0]*nx + hole[:, 2]*ny, hole[:, 2]*nx + hole[:, 1]*ny), dim=1)
    return torch.stack([torch.linalg.vector_norm(field) for field in
                        (pde, top_res, right[:, ::2], hole_res, -left[:, 2])])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adam-steps", type=int, default=50000)
    parser.add_argument("--output", type=Path, default=ROOT / "results/pinn")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    args = parser.parse_args()
    if args.adam_steps < 1:
        parser.error("--adam-steps must be positive")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    torch.set_num_threads(1)
    output = (ROOT / args.output).resolve()
    output.mkdir(exist_ok=True, parents=True)
    ckpt = output / "model.pt"
    if ckpt.exists() and torch.load(ckpt, map_location="cpu", weights_only=True).get("objective") != OBJECTIVE:
        raise ValueError("The output directory belongs to another model.")
    config = dict(width=60, hidden_layers=6, seed=1234, young_modulus=1000., poisson_ratio=0.3,
                  origin=[0., 0.], length_ref=2., pressure_ref=20., displacement_ref=0.04,
                  force_ref=40., normalization="pressure_based_E_v1")
    model = DisplacementNet(config).to(device)
    model.initialize(config["seed"])
    digest = hashlib.sha256()
    for par in model.parameters():
        digest.update(par.detach().cpu().numpy().tobytes())
    points, counts, normal = collocation(device)
    initial = loss_components(model, points, counts, normal).detach().cpu().numpy()
    print("Initialized", digest.hexdigest(), "points", counts, "initial loss terms", initial, flush=True)
    milestones = [int(0.4 * args.adam_steps), int(0.7 * args.adam_steps)]
    lr = torch.tensor(0.001, dtype=torch.float64, device=device)
    cuda = device.type == "cuda"
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, capturable=cuda, foreach=cuda)

    def step():
        optimizer.zero_grad(set_to_none=True)
        terms = loss_components(model, points, counts, normal)
        torch.autograd.backward(terms.sum(), inputs=tuple(model.parameters()))
        optimizer.step()
        return terms.detach()

    graph = None
    start = time.perf_counter()
    with (output / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("stage", "iteration", "loss", "lr", "elapsed_seconds", *TERM_NAMES))
        for i in range(1, args.adam_steps + 1):
            rate = 0.001 * 0.1 ** sum(i > m for m in milestones)
            if i == 1 or i - 1 in milestones:
                lr.fill_(rate)
            if cuda and i == 5:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    values = step()
            if graph is None:
                values = step()
            else:
                graph.replay()
            fields = values.cpu().numpy()
            if not np.isfinite(fields).all():
                raise FloatingPointError(f"Non-finite loss at step {i}: {fields}")
            elapsed = time.perf_counter() - start
            writer.writerow(("adam", i, fields.sum(), rate, elapsed, *fields))
            if i == 1 or i % 250 == 0 or i == args.adam_steps:
                stream.flush()
                print(f"[Adam] {i}/{args.adam_steps} loss={fields.sum():.7g} time={elapsed:.1f}s", flush=True)
    final = loss_components(model, points, counts, normal).detach().cpu().numpy()
    training = dict(initial_loss=float(initial.sum()), final_loss=float(final.sum()),
                    initial_loss_components=dict(zip(TERM_NAMES, initial.tolist())),
                    final_loss_components=dict(zip(TERM_NAMES, final.tolist())),
                    collocation_counts=dict(zip(TERM_NAMES, counts)), weights=[1.0]*len(TERM_NAMES),
                    adam_steps=args.adam_steps, adam_scheduler_milestones=milestones, adam_initial_lr=0.001,
                    device=str(next(model.parameters()).device), seed=config["seed"], lbfgs_steps=0,
                    training_seconds=time.perf_counter()-start, initial_parameters_sha256=digest.hexdigest())
    torch.save(dict(format_version=1, objective=OBJECTIVE, model_config=config,
                    state_dict=model.state_dict(), training=training), ckpt)
    print("Final loss terms:", training["final_loss_components"], flush=True)


if __name__ == "__main__":
    main()
