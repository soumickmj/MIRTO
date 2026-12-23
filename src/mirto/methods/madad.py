"""MAD-AD: a masked diffusion model, trained on healthy brains, restores the latent of a slice by partial DDIM sampling.

The anomaly map is the smoothed difference between the decoded input latent and the decoded restored latent.
Beizaee, Lodygensky, Desrosiers and Dolz, IPMI 2025, arXiv:2502.16943.
Upstream: https://github.com/farzad-bz/MAD-AD
"""

from __future__ import annotations

import numpy as np
import torch
from safetensors.torch import load_file
from scipy.ndimage import gaussian_filter, zoom

from .base import Bank, Method
from .reflect import convert, load_vae  # same checkpoint layout and the same autoencoder

__all__ = ["Adapter", "convert"]

SIZE = 256
BATCH = 8
STEPS = 10


class Adapter(Method):
    def load(self) -> None:
        from diffusion_x0 import create_diffusion
        from models import UNET_models

        model = UNET_models["UNet_L"]()
        model.load_state_dict(load_file(self.weights / "model.safetensors"))
        self.model = model.eval().to(self.device)
        self.vae = load_vae(self.weights, self.device)
        self.diffusion = create_diffusion(timestep_respacing=f"ddim{STEPS}", predict_xstart=True, sigma_small=False,
                                          learn_sigma=False, diffusion_steps=STEPS)

    @torch.no_grad()
    def run(self, t2: np.ndarray, extra: dict) -> Bank:
        torch.manual_seed(self.seed)
        depth = t2.shape[2]
        ids = np.arange(int(depth * 0.15), int(depth * 0.85))
        slices = [_prepare(t2[:, :, z].astype(np.float32)) for z in ids]
        x = torch.from_numpy(np.stack([s[0] for s in slices]))[:, None]
        brain = torch.from_numpy(np.stack([s[1] for s in slices]))[:, None]

        maps = []
        for batch, mask in zip(x.split(BATCH), brain.split(BATCH)):
            encoded = self.vae.encode(batch.to(self.device))
            # 1 keeps the latent (patches that are not almost all brain), 0 lets the model restore it
            keep = (torch.nn.functional.avg_pool2d(mask.to(self.device), 16) < 0.9).float()
            keep = keep.repeat_interleave(2, 2).repeat_interleave(2, 3).expand_as(encoded)
            restored = self.diffusion.ddim_sample_loop(
                self.model, encoded.shape, noise=encoded, clip_denoised=False, t=STEPS,
                model_kwargs={"mask": keep}, device=self.device, eta=0.5,
            )
            diff = (self.vae.decode(restored) - self.vae.decode(encoded)).abs().mean(dim=1).cpu().numpy()
            maps += [gaussian_filter(np.clip(d, 0.0, 0.25) * 4, sigma=5) for d in diff]
        maps = np.stack(maps).astype(np.float32) * brain[:, 0].numpy()
        return Bank(maps=maps, slice_ids=ids.astype(np.int32), brain=brain[:, 0].numpy().astype(np.uint8))


def _prepare(plane: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One slice, scaled by the 1st and 99th percentile of its own foreground, in [-1, 1], and its brain mask."""
    mask = plane > 0
    image = np.zeros_like(plane)
    if mask.any():
        low, high = np.percentile(plane[mask], (1, 99))
        image = ((np.clip(plane, low, high) - low) / (high - low + 1e-8)).astype(np.float32) * mask
    image = zoom(image, SIZE / plane.shape[0], order=1)
    mask = zoom(mask.astype(np.float32), SIZE / plane.shape[0], order=0) > 0.5
    return (image - 0.5) / 0.5, mask.astype(np.float32)
