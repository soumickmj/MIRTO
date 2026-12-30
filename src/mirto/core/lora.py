"""LoRA (Hu et al., arXiv:2106.09685) for any network: the weights stay fixed and only a small addition of low rank is trained.

    add_lora(network, rank=8)      # after the weights are loaded, before the optimiser is made

``state_dict()`` returns the sum under the usual names, so checkpoints look like those of the network without LoRA. Needs only PyTorch:
the training code of the authors uses this file too.
"""
import math

import torch
from torch import nn
from torch.nn.utils import parametrize

LAYERS = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)
PLACE = "parametrizations.weight."


class LowRank(nn.Module):
    def __init__(self, weight: torch.Tensor, rank: int):
        super().__init__()
        rows, columns = weight.shape[0], weight[0].numel()
        self.up = nn.Parameter(weight.new_zeros(rows, rank))  # zero, so training starts from the given weights
        self.down = nn.Parameter(weight.new_empty(rank, columns))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))

    def forward(self, weight):
        return weight + (self.up @ self.down).view_as(weight)


def _merge(layer, state, prefix, _):
    for key in [k for k in state if k.startswith(prefix + PLACE)]:
        del state[key]
    state[prefix + "weight"] = layer.weight.detach()


def _split(layer, state, prefix, *_):
    """Load plain weights: they become the fixed part, and the addition starts again at zero."""
    if prefix + "weight" in state:
        low = layer.parametrizations.weight[0]
        state[prefix + PLACE + "original"] = state.pop(prefix + "weight")
        state[prefix + PLACE + "0.up"], state[prefix + PLACE + "0.down"] = torch.zeros_like(low.up), low.down.detach()


def add_lora(network: nn.Module, rank: int) -> int:
    """Fix all parameters and add trainable matrices to the linear and convolution layers that were trainable. Returns their number."""
    layers = [m for m in network.modules() if isinstance(m, LAYERS) and m.weight.requires_grad
              and rank * (m.weight.shape[0] + m.weight[0].numel()) < m.weight.numel()]  # fmt: skip
    if rank < 1 or not layers:
        raise ValueError(f"no layer can take LoRA of rank {rank}")
    before = sum(p.numel() for p in network.parameters() if p.requires_grad)
    network.requires_grad_(False)
    for layer in layers:
        parametrize.register_parametrization(layer, "weight", LowRank(layer.weight, rank))
        layer._register_state_dict_hook(_merge)
        layer._register_load_state_dict_pre_hook(_split, with_module=True)
    after = sum(p.numel() for p in network.parameters() if p.requires_grad)
    print(f"LoRA of rank {rank} on {len(layers)} layers: {after:,} of {before:,} parameters are trained", flush=True)
    return len(layers)
