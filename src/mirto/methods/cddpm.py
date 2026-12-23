"""cDDPM: a diffusion model conditioned on a latent code of the noise-free slice rebuilds a healthy version of that slice
from a copy with simplex noise. The anomaly map is the absolute difference to the input, after brain-mask erosion and a 3-D
median filter.

Behrendt et al., "Guided Reconstruction with Conditioned Diffusion Models for Unsupervised Anomaly Detection in Brain MRIs",
Computers in Biology and Medicine, 2025, doi:10.1016/j.compbiomed.2025.109660,
https://github.com/FinnBehrendt/Conditioned-Diffusion-Models-UAD
"""
from __future__ import annotations

import numpy as np
import torch

from .base import Bank
from .uccd import Adapter as ConditionedDiffusion
from .uccd import convert

__all__ = ["Adapter", "convert"]


class Adapter(ConditionedDiffusion):
    encoder_name, condition_size = "resnet18", 512
    steps = (499,)
    mixed_precision = False

    @torch.inference_mode()
    def run(self, t2: np.ndarray, extra: dict) -> Bank:
        # The maps of this method keep the (x, y, z) order, and the resize to 256 x 256 acts on y and z. This is the layout
        # of the study, for which the back-transform is defined.
        return self.bank(*self.residual(t2))
