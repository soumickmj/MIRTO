"""StRegA: a context-encoding variational autoencoder reconstructs tissue label maps of healthy brains, slice by slice.
The anomaly map is where the reconstruction exceeds the input. The input is the FSL FAST segmentation of the T2 volume.

Chatterjee et al., "StRegA: Unsupervised anomaly detection in brain MRIs using a compact context-encoding variational
autoencoder", Computers in Biology and Medicine, 2022, arXiv:2201.13271, https://github.com/soumickmj/StRegA
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .base import Bank, Method

SIDE = 256


def convert(checkpoint: Path, out: Path) -> None:
    """Accepts a training checkpoint (dictionary with ``state_dict``) or a bare state dictionary."""
    # the stored validation loss is a NumPy scalar, pickled under the module path of NumPy 1
    numpy_scalars = [(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.dtype, np.dtypes.Float64DType]
    with torch.serialization.safe_globals(numpy_scalars):
        ckpt = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    state = ckpt.get("state_dict", ckpt)
    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in state.items()}, str(out / "model.safetensors"))


class Adapter(Method):
    def load(self) -> None:
        from ccevae import VAE

        with torch.device("meta"):  # the weights are large, so nothing is initialised only to be overwritten
            self.model = VAE(input_size=(1, SIDE, SIDE), z_dim=1024, fmap_sizes=(16, 64, 256, 1024),
                             activation_op=torch.nn.PReLU)
        state = load_file(str(self.weights / "model.safetensors"), device=str(self.device))
        self.model.load_state_dict(state, assign=True)
        self.model.eval()

    @torch.no_grad()
    def run(self, t2: np.ndarray, extra: dict) -> Bank:
        tissue = extra.get("tissue")
        if tissue is None:
            raise ValueError("StRegA needs extra['tissue']: the FSL FAST tissue labels (0 to 3) of the T2 volume")
        if tissue.shape != t2.shape:
            raise ValueError(f"extra['tissue'] has shape {tissue.shape}, the T2 volume {t2.shape}")

        x = np.moveaxis(np.asarray(tissue, np.float32), 2, 0)
        pad = [SIDE - n for n in x.shape[1:]]
        if min(pad) < 0:
            raise ValueError(f"slices larger than {SIDE} x {SIDE} are not supported")
        x = np.pad(x, ((0, 0), *[(p // 2, p - p // 2) for p in pad]))
        x = torch.from_numpy(x)[:, None].to(self.device)
        low, high = x.amin((2, 3), keepdim=True), x.amax((2, 3), keepdim=True)
        x = torch.where(high != 0, (x - low) / high, x)

        torch.manual_seed(self.seed)  # the latent code is sampled, also at test time
        # one batch of all slices, as in the study: the random draw depends on it
        with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
            reconstruction, _ = self.model(x)
        maps = (reconstruction.float() - x).clamp(min=0)[:, 0].cpu().numpy()
        return Bank(maps=maps, slice_ids=np.arange(len(maps), dtype=np.int32))
