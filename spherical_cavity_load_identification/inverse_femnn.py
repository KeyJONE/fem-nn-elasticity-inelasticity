"""Load identification from dimensionless FE equilibrium and sparse displacement data."""

import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


class SparseElasticForce(torch.autograd.Function):
    """Apply a fixed CSR stiffness and its stored transpose for backpropagation."""

    @staticmethod
    def forward(ctx, disp, stiffness, transpose):
        ctx.save_for_backward(transpose)
        return torch.sparse.mm(stiffness, disp[:, None]).ravel()

    @staticmethod
    def backward(ctx, gradient):
        transpose, = ctx.saved_tensors
        return torch.sparse.mm(transpose, gradient[:, None].contiguous()).ravel(), None, None


def csr_tensor(matrix, device):
    matrix = matrix.tocsr()
    return torch.sparse_csr_tensor(
        torch.as_tensor(matrix.indptr, dtype=torch.int32, device=device),
        torch.as_tensor(matrix.indices, dtype=torch.int32, device=device),
        torch.as_tensor(matrix.data, dtype=torch.float64, device=device), size=matrix.shape)


class InverseNet(nn.Module):
    """Nodal dimensionless displacement and log of the dimensionless traction."""

    def __init__(self):
        super().__init__()
        widths = [3] + [40] * 5 + [3]
        self.layers = nn.ModuleList(
            nn.Linear(n_in, n_out, dtype=torch.float64)
            for n_in, n_out in zip(widths[:-1], widths[1:])
        )
        self.eta = nn.Parameter(torch.tensor(math.log(0.5), dtype=torch.float64))

    def initialize(self):
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight, gain=nn.init.calculate_gain("tanh"))
            nn.init.zeros_(layer.bias)

    def forward(self, coordinates):
        values = coordinates
        for layer in self.layers[:-1]:
            values = torch.tanh(layer(values))
        # Each coordinate is zero on the symmetry plane normal to that component.
        return coordinates * self.layers[-1](values)


def train_inverse(xy_nd, K_nd, f_unit_nd, free, obs_dofs, obs_nd, output_dir, nsteps=50000,
                  equilibrium_weight=1.0):
    """Minimize the weighted equilibrium norm plus the observation norm."""
    if not math.isfinite(equilibrium_weight) or equilibrium_weight <= 0:
        raise ValueError("The equilibrium weight must be finite and positive.")
    free = np.asarray(free, dtype=np.int64).reshape(-1)
    obs_dofs = np.asarray(obs_dofs, dtype=np.int64).reshape(-1)
    obs_nd = np.asarray(obs_nd, dtype=np.float64).reshape(-1)
    if nsteps < 1 or len(obs_dofs) == 0 or len(obs_dofs) != len(obs_nd):
        raise ValueError("Require positive nsteps and one reading per observed DOF.")
    if not np.isin(obs_dofs, free).all():
        raise ValueError("Observed DOFs must be in the set of free DOFs.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cuda = device.type == "cuda"
    torch.set_num_threads(1)
    torch.manual_seed(1234)
    network = InverseNet().to(device)
    network.initialize()
    xy = torch.as_tensor(xy_nd, dtype=torch.float64, device=device)
    if xy.ndim != 2 or xy.shape[1] != 3 or K_nd.shape != (xy.numel(), xy.numel()):
        raise ValueError("The stiffness and coordinates must correspond to three DOFs per node.")
    # The stiffness and its transpose are reused for all training iterations.
    restricted = K_nd[free, :]
    stiffness = csr_tensor(restricted, device)
    transpose = csr_tensor(restricted.T, device)
    free_load = np.asarray(f_unit_nd).reshape(-1)[free]
    force = torch.as_tensor(free_load, dtype=torch.float64, device=device)
    selected = torch.as_tensor(obs_dofs, dtype=torch.long, device=device)
    measured = torch.as_tensor(obs_nd, dtype=torch.float64, device=device)
    lr = torch.tensor(0.001, dtype=torch.float64, device=device)
    optimizer = torch.optim.Adam(network.parameters(), lr=lr, capturable=cuda, foreach=cuda)

    def terms():
        disp = network(xy).reshape(-1)
        pressure = network.eta.exp()
        eq = torch.linalg.vector_norm(SparseElasticForce.apply(disp, stiffness, transpose) - pressure * force)
        data = torch.linalg.vector_norm(disp[selected] - measured)
        return pressure, eq, data

    def update():
        optimizer.zero_grad(set_to_none=True)
        _, eq, data = terms()
        (equilibrium_weight * eq + data).backward()
        optimizer.step()

    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    columns = ["step", "p_nd", "equilibrium_norm", "data_norm", "loss", "lr", "elapsed_seconds"]
    start = time.perf_counter()
    graph = None
    milestones = (int(0.4 * nsteps), int(0.7 * nsteps))
    rate = 0.001
    with (output_dir / "history.csv").open("w", newline="", encoding="utf-8") as log:
        writer = csv.writer(log)
        writer.writerow(columns)
        for step in range(nsteps + 1):
            if step > 0:
                new_rate = 0.001 * 0.1 ** sum(step > k for k in milestones)
                if new_rate != rate:
                    lr.fill_(new_rate)
                    rate = new_rate
                if cuda and step == 5:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        update()
                if graph is None:
                    update()
                else:
                    graph.replay()
            if step <= 1 or step % 100 == 0 or step == nsteps:
                with torch.no_grad():
                    pressure, eq, data = torch.stack(terms()).cpu().tolist()
                if not np.isfinite([pressure, eq, data]).all():
                    raise FloatingPointError(f"Nonfinite training output at step {step}.")
                elapsed = time.perf_counter() - start
                writer.writerow([step, pressure, eq, data, equilibrium_weight * eq + data, rate, elapsed])
                log.flush()
                if step % 5000 == 0 or step == nsteps:
                    print(f"Adam {step:5d}/{nsteps}  p={pressure:.7f}  "
                          f"equilibrium={eq:.6g}  data={data:.6g}  time={elapsed:.1f}s", flush=True)

    summary = dict(p_hat=pressure, equilibrium_norm=eq, data_norm=data,
                   loss=equilibrium_weight * eq + data, equilibrium_weight=equilibrium_weight,
                   adam_steps=nsteps, adam_initial_lr=0.001, adam_milestones=list(milestones),
                   initial_p_nd=0.5, training_seconds=elapsed, seed=1234,
                   device=str(device), device_name=torch.cuda.get_device_name() if cuda else "CPU")
    torch.save({"model_state_dict": network.state_dict(), "training": summary,
                "width": 40, "hidden_layers": 5}, output_dir / "model.pt")
    return summary
