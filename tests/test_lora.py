import copy

import pytest
import torch
from torch import nn

from mirto.core.lora import add_lora


def network():
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv3d(8, 16, 3, padding=1, groups=2), nn.BatchNorm3d(16), nn.Flatten(), nn.Linear(16 * 8, 32), nn.PReLU(), nn.Linear(32, 32))
    net[5].requires_grad_(False)  # as the fixed encoders of the methods
    return net


def test_only_low_rank_changes_and_the_names_stay():
    net = network()
    old = copy.deepcopy(net.state_dict())
    assert add_lora(net, 2) == 2
    new = net.state_dict()
    assert new.keys() == old.keys() and all(torch.equal(old[k], new[k]) for k in old)

    average = copy.deepcopy(net)
    net.eval()
    optimiser = torch.optim.AdamW(net.parameters(), lr=0.01, weight_decay=0.1)
    for _ in range(3):
        optimiser.zero_grad()
        net(torch.randn(4, 8, 2, 2, 2)).square().mean().backward()
        optimiser.step()
    new = net.state_dict()
    changed = {k for k in old if not torch.equal(old[k], new[k])}
    assert changed == {"0.weight", "3.weight"}
    assert all(torch.linalg.matrix_rank((new[k] - old[k]).flatten(1).double(), rtol=1e-4) <= 2 for k in changed)
    assert all(torch.equal(old[k], v) for k, v in average.state_dict().items())

    plain = network()
    plain.load_state_dict(new)  # a merged checkpoint fits the network without LoRA
    x = torch.randn(2, 8, 2, 2, 2)
    torch.testing.assert_close(plain.eval()(x), net(x))
    average.load_state_dict(new)  # and one with LoRA
    torch.testing.assert_close(average.eval()(x), net(x))


def test_nothing_to_train():
    with pytest.raises(ValueError):
        add_lora(nn.Sequential(nn.Linear(4, 4).requires_grad_(False)), 1)
