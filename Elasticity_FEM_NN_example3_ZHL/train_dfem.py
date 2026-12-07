"""Train by minimizing signed nondimensional discrete FEM potential energy."""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch

from model import DisplacementNet
from evaluate_fields import evaluate_checkpoint


ROOT = Path(__file__).resolve().parent
OBJECTIVE = "discrete_potential_energy"


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adam-steps", type=int, default=50000)
    parser.add_argument("--adam-stop-after", type=int, default=None,
                        help="Stop Adam early without shortening the --adam-steps learning-rate schedule.")
    parser.add_argument("--lbfgs-steps", type=int, default=0,
                        help="Optional L-BFGS iterations after Adam (default: disabled).")
    parser.add_argument("--output", type=Path, default=Path("results/dfem"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--evaluate", action="store_true",
                        help="Load OUTPUT/model.pt and evaluate without training.")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--threads", type=int, default=1,
                        help="PyTorch CPU threads; one avoids overhead for this small network.")
    args = parser.parse_args()
    if args.adam_steps < 0 or args.lbfgs_steps < 0:
        parser.error("optimizer step counts must be nonnegative")
    if args.adam_stop_after is not None and not (1 <= args.adam_stop_after <= args.adam_steps):
        parser.error("--adam-stop-after must be between 1 and --adam-steps")
    if args.log_every < 1 or args.threads < 1:
        parser.error("--log-every and --threads must be positive")
    if not args.evaluate and args.adam_steps + args.lbfgs_steps == 0:
        parser.error("training requires at least one optimizer step; use --evaluate to load a model")
    return args


def read_system(device):
    data = sio.loadmat(ROOT / "data/coarse_system.mat", spmatrix=True)
    coordinates = np.asarray(data["node_coord"], dtype=np.float64)
    matrix = data["K_original"].tocoo()
    force = np.asarray(data["F_noreact"], dtype=np.float64).reshape(-1, 1)
    free = np.asarray(data["free_dofs"], dtype=np.int64).reshape(-1)
    fixed = np.asarray(data["fixed_dofs"], dtype=np.int64).reshape(-1)
    ndof = 2 * len(coordinates)
    if matrix.shape != (ndof, ndof) or force.shape != (ndof, 1):
        raise ValueError("inconsistent coarse matrix/force/coordinate dimensions")
    if not np.array_equal(np.sort(np.r_[free, fixed]), np.arange(ndof)):
        raise ValueError("free_dofs and fixed_dofs must partition all zero-based DOFs")
    length_ref = float(np.ptp(coordinates, axis=0).max())
    pressure_ref = 10.0 * float(coordinates[:, 0].max())
    young_modulus = 1000.0
    config = {
        "width": 60, "hidden_layers": 6, "seed": 1234,
        "young_modulus": young_modulus, "poisson_ratio": 0.3,
        "origin": coordinates.min(axis=0).tolist(),
        "length_ref": length_ref, "pressure_ref": pressure_ref,
        "displacement_ref": pressure_ref * length_ref / young_modulus,
        "force_ref": pressure_ref * length_ref,
        "normalization": "pressure_based_E_v1",
    }
    stiffness_nd = torch.sparse_coo_tensor(
        torch.as_tensor(np.vstack((matrix.row, matrix.col)), dtype=torch.long, device=device),
        torch.as_tensor(matrix.data / young_modulus, dtype=torch.float64, device=device),
        size=matrix.shape, device=device,
    ).coalesce()
    force_nd = torch.as_tensor(force / config["force_ref"], dtype=torch.float64, device=device)
    xy = torch.as_tensor(coordinates, dtype=torch.float64, device=device)
    free_tensor = torch.as_tensor(free, dtype=torch.long, device=device)
    return xy, stiffness_nd, force_nd, free_tensor, config


def compute_loss(model, coordinates, stiffness_nd, force_nd, free_dofs):
    # dbar = d/Uref, Kbar = K/E, fbar = f/(Pref*Lref).
    # Full-vector quadratic form: hard BCs make all fixed DOFs exactly zero.
    # Pi_bar = Pi/(Uref*Fref); retain its sign and sum, without mean or square.
    # free_dofs is retained in the shared system tuple but is not a loss mask.
    displacement_nd = model.displacement_nd(model.physical_to_nondim(coordinates)).reshape(-1, 1)
    internal_force_nd = torch.sparse.mm(stiffness_nd, displacement_nd)
    return (0.5 * displacement_nd.T @ internal_force_nd
            - displacement_nd.T @ force_nd).squeeze()


def train(model, system, args):
    history = []
    start = time.perf_counter()
    initial_loss = float(compute_loss(model, *system).detach().cpu())
    print(f"Initial signed nondimensional potential energy: {initial_loss:.8e}", flush=True)
    model.train()
    adam = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        adam, milestones=[int(0.4 * args.adam_steps), int(0.7 * args.adam_steps)], gamma=0.1
    )
    actual_adam_steps = args.adam_stop_after if args.adam_stop_after is not None else args.adam_steps
    adam_start = time.perf_counter()
    for iteration in range(1, actual_adam_steps + 1):
        adam.zero_grad(set_to_none=True)
        loss = compute_loss(model, *system)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite Adam loss")
        loss.backward()
        lr = adam.param_groups[0]["lr"]
        adam.step()
        scheduler.step()
        value = float(loss.detach().cpu())
        history.append(dict(stage="adam", iteration=iteration, loss=value, lr=lr,
                            elapsed_seconds=time.perf_counter() - start))
        if iteration == 1 or iteration % args.log_every == 0 or iteration == actual_adam_steps:
            print(f"[Adam] {iteration:6d}/{args.adam_steps} | potential_energy={value:.8e}", flush=True)
    adam_seconds = time.perf_counter() - adam_start
    lbfgs_start = time.perf_counter()
    if args.lbfgs_steps:
        lbfgs = torch.optim.LBFGS(
            model.parameters(), lr=1.0, max_iter=args.lbfgs_steps,
            max_eval=max(50000, int(1.25 * args.lbfgs_steps)),
            tolerance_grad=1e-7, tolerance_change=1e-9, history_size=100,
        )
        evaluations = 0

        def closure():
            nonlocal evaluations
            lbfgs.zero_grad(set_to_none=True)
            loss = compute_loss(model, *system)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite L-BFGS loss")
            loss.backward()
            evaluations += 1
            value = float(loss.detach().cpu())
            history.append(dict(stage="lbfgs", iteration=evaluations, loss=value, lr=1.0,
                                elapsed_seconds=time.perf_counter() - start))
            if evaluations == 1 or evaluations % args.log_every == 0:
                print(f"[L-BFGS] closure {evaluations:6d} | potential_energy={value:.8e}", flush=True)
            return loss

        lbfgs.step(closure)
    lbfgs_seconds = time.perf_counter() - lbfgs_start
    final_loss = float(compute_loss(model, *system).detach().cpu())
    if not np.isfinite(final_loss):
        raise FloatingPointError("nonfinite final loss")
    print(f"Final signed nondimensional potential energy: {final_loss:.8e}", flush=True)
    return history, dict(objective=OBJECTIVE, initial_loss=initial_loss, final_loss=final_loss,
                         adam_seconds=adam_seconds, lbfgs_seconds=lbfgs_seconds,
                         training_seconds=time.perf_counter() - start,
                         adam_steps=actual_adam_steps, adam_planned_steps=args.adam_steps,
                         lbfgs_steps=args.lbfgs_steps,
                         adam_initial_lr=0.001, seed=1234,
                         adam_scheduler_milestones=[int(0.4 * args.adam_steps), int(0.7 * args.adam_steps)],
                         device=str(next(model.parameters()).device), threads=args.threads)


def main():
    args = arguments()
    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    xy, stiffness, force, free, config = read_system(device)
    system = (xy, stiffness, force, free)
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    print(f"Device: {device}; dtype: float64; coarse nodes: {len(xy)}; free DOFs: {len(free)}", flush=True)
    checkpoint_path = output / "model.pt"
    history_path = output / "history.csv"
    # Keep results from the other objective safe, including an explicit --output.
    if checkpoint_path.exists():
        existing = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if existing.get("objective") != OBJECTIVE:
            raise ValueError("output contains a checkpoint from another objective; choose an energy output directory")
        del existing
    if args.evaluate:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint["model_config"] != config:
            raise ValueError("checkpoint architecture, material or normalization does not match this case")
        evaluate_checkpoint(output)
        return

    model = DisplacementNet(config).to(device)
    model.initialize(config["seed"])
    history, training = train(model, system, args)
    torch.save({"format_version": 1, "objective": OBJECTIVE, "state_dict": model.state_dict(),
                "model_config": config, "training": training}, checkpoint_path)
    with history_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("stage", "iteration", "loss", "lr", "elapsed_seconds"))
        writer.writeheader()
        writer.writerows(history)
    evaluate_checkpoint(output)
    print(f"Results saved to: {output}", flush=True)


if __name__ == "__main__":
    main()
