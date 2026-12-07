"""Displacement network and direct AD stresses for the beam with a hole."""

import numpy as np
import torch
from torch import nn


class DisplacementNet(nn.Module):
    """Original architecture: one input + six hidden tanh layers, width 60."""

    def __init__(self, config):
        super().__init__()
        self.config = dict(config)
        width = config["width"]
        self.input_layer = nn.Linear(2, width, dtype=torch.float64)
        self.hidden_layers = nn.ModuleList(
            nn.Linear(width, width, dtype=torch.float64)
            for _ in range(config["hidden_layers"])
        )
        self.output_layer = nn.Linear(width, 2, dtype=torch.float64)
        self.register_buffer("origin", torch.tensor(config["origin"], dtype=torch.float64))
        self.register_buffer("length_ref", torch.tensor(config["length_ref"], dtype=torch.float64))
        self.register_buffer("displacement_ref", torch.tensor(config["displacement_ref"], dtype=torch.float64))

    def initialize(self, seed):
        torch.manual_seed(seed)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=nn.init.calculate_gain("tanh"))
                nn.init.zeros_(module.bias)

    def forward(self, xy_nd):
        value = torch.tanh(self.input_layer(xy_nd))
        for layer in self.hidden_layers:
            value = torch.tanh(layer(value))
        return self.output_layer(value)

    def displacement_nd(self, xy_nd):
        raw = self(xy_nd)
        # Exact homogeneous constraints: ux=0 at x=0; ux=uy=0 at y=0.
        ux = xy_nd[:, 0:1] * xy_nd[:, 1:2] * raw[:, 0:1]
        uy = xy_nd[:, 1:2] * raw[:, 1:2]
        return torch.cat((ux, uy), dim=1)

    def physical_to_nondim(self, xy):
        return (xy - self.origin) / self.length_ref

    def displacement(self, xy):
        return self.displacement_ref * self.displacement_nd(self.physical_to_nondim(xy))


def evaluate_fields(model, coordinates, batch_size=2048):
    """Evaluate displacement and plane-stress components directly at these nodes.

    Derivatives are of the network with respect to nondimensional coordinates.
    No finite-element stress recovery or interpolation enters NN stresses.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    coordinates = np.asarray(coordinates, dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2 or not len(coordinates):
        raise ValueError("coordinates must have nonempty shape (n, 2)")
    model.eval()
    device = next(model.parameters()).device
    nu = model.config["poisson_ratio"]
    mu_nd = 1.0 / (2.0 * (1.0 + nu))
    lambda_nd = nu / (1.0 - nu * nu)  # plane stress, lambda_ps / E
    pressure_ref = model.config["pressure_ref"]
    all_uv, all_sigma = [], []
    for start in range(0, len(coordinates), batch_size):
        with torch.enable_grad():
            xy = torch.as_tensor(coordinates[start:start + batch_size], dtype=torch.float64, device=device)
            xy_nd = model.physical_to_nondim(xy).detach().requires_grad_(True)
            uv_nd = model.displacement_nd(xy_nd)
            grad_u = torch.autograd.grad(uv_nd[:, 0].sum(), xy_nd, retain_graph=True)[0]
            grad_v = torch.autograd.grad(uv_nd[:, 1].sum(), xy_nd)[0]
            sigma = pressure_ref * torch.stack((
                (lambda_nd + 2 * mu_nd) * grad_u[:, 0] + lambda_nd * grad_v[:, 1],
                lambda_nd * grad_u[:, 0] + (lambda_nd + 2 * mu_nd) * grad_v[:, 1],
                mu_nd * (grad_u[:, 1] + grad_v[:, 0]),
            ), dim=1)
            all_uv.append((model.displacement_ref * uv_nd).detach().cpu().numpy())
            all_sigma.append(sigma.detach().cpu().numpy())
    uv, sigma = np.concatenate(all_uv), np.concatenate(all_sigma)
    return {
        "node_coord": coordinates,
        "U_pred": uv.reshape(-1, 1),
        "displacement": uv,
        "sigma_x": sigma[:, 0:1],
        "sigma_y": sigma[:, 1:2],
        "sigma_xy": sigma[:, 2:3],
    }
