"""3-input / 3-output extension of Zilong Zhang's original tanh network."""
import torch
from torch import nn
import numpy as np


class NeuralNet(nn.Module):
    def __init__(self, hidden_layers=(60,60,60,60,60), seed=1234, input_dimension=3):
        super().__init__()
        torch.manual_seed(seed)
        widths = [input_dimension, *hidden_layers, 3]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(widths[:-1], widths[1:]))
        for layer in self.layers[:-1]:
            nn.init.xavier_uniform_(layer.weight, gain=nn.init.calculate_gain('tanh'))
            nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = torch.tanh(layer(x))
        return self.layers[-1](x)


def symmetric_fourier_coordinates(unit_coordinates, frequencies):
    """Fixed input encoding; no trainable nodal coefficients.

    Only for a complete Cartesian block symmetric about x=y=1/2. Reflection
    parity is imposed on displacements; all elements still enter the loss.
    Mesh-index coordinates resolve the graded mesh without changing FEM geometry.
    """
    coordinates = unit_coordinates.detach().cpu().numpy()
    levels = [np.unique(coordinates[:, j]) for j in range(3)]
    if np.prod([len(v) for v in levels]) != len(coordinates):
        raise ValueError('Symmetric features require the complete Cartesian node grid')
    for axis in (0, 1):
        if not np.allclose(levels[axis], 1-levels[axis][::-1], atol=1e-12, rtol=0):
            raise ValueError('Mesh is not reflection symmetric')
    signed = 2*coordinates[:, :2]-1
    reflected = np.column_stack([abs(signed), coordinates[:, 2]])
    unique, inverse = np.unique(reflected.round(12), axis=0, return_inverse=True)
    tensor = lambda value: torch.as_tensor(value, dtype=unit_coordinates.dtype, device=unit_coordinates.device)
    features = tensor(2*unique-1)
    if frequencies:
        warped = np.column_stack([np.interp(unique[:, j], np.unique(unique[:, j]),
                  np.linspace(0, 1, len(np.unique(unique[:, j])))) for j in range(3)])
        phase = tensor(warped)[:, :, None]*tensor(frequencies)[None,None,:]*np.pi
        features = torch.cat([features,tensor(2*warped-1),torch.sin(phase).flatten(1),torch.cos(phase).flatten(1)],1)
    return (features, torch.as_tensor(inverse, device=unit_coordinates.device),
            tensor(np.column_stack([signed, np.ones(len(signed))])))


def block_lifting(unit_coordinates, normalized_patch):
    """Continuous prescribed-load lifting, exactly one on the centered top patch."""
    x0,x1,y0,y1 = normalized_patch
    if not (abs(x0+x1-1)<1e-12 and abs(y0+y1-1)<1e-12):
        raise ValueError('Symmetric network requires a centered loading patch')
    xi,eta,zeta = unit_coordinates.unbind(-1)
    distance2 = torch.relu(abs(2*xi-1)-(x1-x0)).square()+torch.relu(abs(2*eta-1)-(y1-y0)).square()
    lifting = zeta*torch.exp(-4*distance2-12*(1-zeta).square())
    factors = torch.stack([4*xi*(1-xi)*zeta,4*eta*(1-eta)*zeta,zeta],-1)
    return lifting, factors


def hard_displacement(raw, unit_coordinates, constrained, patch, prescribed_bar):
    """xi,eta,zeta in [0,1]; output and prescribed displacement in U_ref units.

    Side tangential components remain free. The last where replaces ONLY the
    patch z component. These prescribed values still enter the FE strain.
    """
    xi, eta, zeta = unit_coordinates.unbind(-1)
    factors = torch.stack((4*xi*(1-xi)*zeta, 4*eta*(1-eta)*zeta, zeta), dim=-1)
    u = torch.where(constrained, torch.zeros_like(raw), raw*factors)
    z = torch.where(patch, torch.as_tensor(prescribed_bar, dtype=raw.dtype, device=raw.device), u[:, 2])
    return torch.stack((u[:, 0], u[:, 1], z), dim=-1)
