"""
@author: Zilong Zhang
2026.08.28
NN and stress
"""

import torch
import torch.nn as nn


class NeuralNet(nn.Module):

    def __init__(self, input_dimension, output_dimension, hidden_layers, activation='tanh', retrain_seed=1234):
        super(NeuralNet, self).__init__()

        self.input_dimension = input_dimension
        self.output_dimension = output_dimension
        self.hidden_layers_config = hidden_layers
        self.activation_name = activation
        self.input_layer = nn.Linear(input_dimension, hidden_layers[0])
        self.hidden_layers = nn.ModuleList([nn.Linear(hidden_layers[i], hidden_layers[i + 1])
                                            for i in range(len(hidden_layers) - 1)])
        self.output_layer = nn.Linear(hidden_layers[-1], output_dimension)
        activation_mapping = {'tanh': torch.tanh,
                              'sin': torch.sin,
                              'relu': torch.relu,
                              'sigmoid': torch.sigmoid,
                              'rrelu': torch.nn.RReLU(),
                              'silu': torch.nn.SiLU(),
                              'softplus': torch.nn.Softplus(),
                              'gelu': torch.nn.GELU()}
        self.activation = activation_mapping[activation]
        self.init_xavier(retrain_seed)

    def forward(self, x):
        x = self.activation(self.input_layer(x))
        for layer in self.hidden_layers:
            x = self.activation(layer(x))
        return self.output_layer(x)

    # Xavier initialization
    def init_xavier(self, retrain_seed):
        torch.manual_seed(retrain_seed)
        gain = (nn.init.calculate_gain('tanh') if self.activation_name == 'tanh' else 1.0)
        for layer in [self.input_layer, *self.hidden_layers]:
            nn.init.xavier_uniform_(layer.weight, gain=gain)
            nn.init.zeros_(layer.bias)

        # raw_displacement=0 gives the hard-constrained affine loading field,
        # a stable mechanical starting point that avoids artificial initial
        # plasticity.  Adam activates the earlier layers after updating this
        # output layer.
        nn.init.zeros_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)


# Stress calculation by tensor
def stressLE(e, young_modulus, poisson_ratio, identity):
    """Compute the linear elastic stress from the elastic strain."""
    lame1 = young_modulus * poisson_ratio / ((1. + poisson_ratio) * (1. - 2. * poisson_ratio))
    mu = young_modulus / (2. * (1. + poisson_ratio))
    trace_e = e[:, 0, 0] + e[:, 1, 1] + e[:, 2, 2]
    return lame1 * torch.einsum('ijk,i->ijk', identity[:len(e), ::], trace_e) + 2 * mu * e

def decomposition(t, identity):
    """Decompose the stress tensor into hydrostatic and deviatoric parts."""
    tr_t = t[:, 0, 0] + t[:, 1, 1] + t[:, 2, 2]
    hydro = torch.einsum('ijk,i->ijk', identity[:len(t), ::], tr_t / 3.)
    dev_ = t - hydro
    return hydro, dev_

def MisesStress(S):
    """Compute the von Mises equivalent stress from the deviatoric stress."""
    return torch.sqrt(1.5 * torch.einsum('ijk,ijk->i', S, S))

def TensorVonMisesStress(stress):
    """Return 3-D von Mises stress for tensors with arbitrary batch axes."""
    s11 = stress[..., 0, 0]
    s22 = stress[..., 1, 1]
    s33 = stress[..., 2, 2]
    s12 = stress[..., 0, 1]
    s23 = stress[..., 1, 2]
    s13 = stress[..., 0, 2]
    mises_squared = 0.5 * ((s11 - s22) ** 2 + (s22 - s33) ** 2 + (s33 - s11) ** 2 + 6.0 * (s12 ** 2 + s23 ** 2 + s13 ** 2))
    return torch.sqrt(torch.clamp(mises_squared, min=0.0))













