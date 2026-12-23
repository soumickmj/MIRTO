"""REFLECT: a rectified flow moves the autoencoder latent of a slice towards healthy anatomy in one step.

The anomaly map averages the difference between the two decoded images and the difference between the two latents.
Beizaee, Hajimiri, Ben Ayed, Lodygensky, Desrosiers and Dolz, MICCAI 2025, arXiv:2508.02889.
Upstream: https://github.com/farzad-bz/REFLECT

The medical KL-f8 autoencoder (https://huggingface.co/farzadbz/Medical-VAE) is shared with MAD-AD.
"""

from __future__ import annotations

import pickle
import types
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import load_file, save_file
from scipy.ndimage import gaussian_filter, zoom
from torch import nn

from .base import Bank, Method

VAE_FILE = "vae_medical_kl_f8.safetensors"
VAE_SCALE = 0.18215
SIZE = 256
BATCH = 8


class _Stub(nn.Module):
    pass


class _Unpickler(pickle.Unpickler):
    """The released autoencoder is a pickled module. Stand-ins are enough to read its tensors."""

    def find_class(self, module, name):
        if module.startswith(("ldm.", "taming.")):
            return _Stub if name[0].isupper() or name == "vgg16" else (lambda *args: None)
        return super().find_class(module, name)


def convert(checkpoint: Path, out: Path, backbone: Path | None = None) -> None:
    """Training checkpoint to ``out/model.safetensors``.

    ``backbone`` is the published autoencoder (``VAE-Medical-klf8.pt``), written to the shared backbone folder.
    """
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model"]
    _save(state, Path(out) / "model.safetensors")
    if backbone is not None:
        loader = types.SimpleNamespace(Unpickler=_Unpickler, load=pickle.load, __name__="pickle")
        vae = torch.load(backbone, map_location="cpu", weights_only=False, pickle_module=loader)
        keep = ("encoder.", "decoder.", "quant_conv.", "post_quant_conv.")  # the rest is the training loss
        state = {k: v for k, v in vae.state_dict().items() if k.startswith(keep)}
        _save(state, Path(out).parent / "backbones" / VAE_FILE)


def _save(state: dict, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in state.items()}, target)


class MedicalVAE(nn.Module):
    """The inference part of the KL-f8 autoencoder, built from the upstream encoder and decoder."""

    def __init__(self):
        super().__init__()
        from ldm.modules.diffusionmodules.model import Decoder, Encoder

        config = dict(ch=128, out_ch=1, ch_mult=(1, 2, 4, 4), num_res_blocks=2, attn_resolutions=[], dropout=0.0,
                      in_channels=1, resolution=SIZE, z_channels=4, double_z=True)
        self.encoder, self.decoder = Encoder(**config), Decoder(**config)
        self.quant_conv = nn.Conv2d(8, 8, 1)
        self.post_quant_conv = nn.Conv2d(4, 4, 1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Scaled mean of the latent distribution."""
        return self.quant_conv(self.encoder(x)).chunk(2, dim=1)[0] * VAE_SCALE

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.post_quant_conv(z / VAE_SCALE))


def load_vae(weights: Path, device: torch.device) -> MedicalVAE:
    vae = MedicalVAE()
    vae.load_state_dict(load_file(weights.parent / "backbones" / VAE_FILE))
    return vae.eval().to(device)


class Adapter(Method):
    def load(self) -> None:
        from medical_models import UNET_models

        model = UNET_models["UNet_L"](in_channels=4, out_channels=4)
        model.load_state_dict(load_file(self.weights / "model.safetensors"))
        self.model = model.eval().to(self.device)
        self.vae = load_vae(self.weights, self.device)

    @torch.no_grad()
    def run(self, t2: np.ndarray, extra: dict) -> Bank:
        torch.manual_seed(self.seed)
        # RAS as nibabel derives it from the header of the study's files: only the first axis is reversed
        vol = np.asarray(t2, np.float32)[::-1]
        vol = np.clip(vol / np.percentile(vol[vol > 0], 99.0), 0.0, 1.0)
        ids = np.flatnonzero((vol > 0).mean(axis=(0, 1)) >= 0.01)

        def plane(a: np.ndarray, how: int) -> np.ndarray:
            return cv2.resize(np.ascontiguousarray(np.rot90(a)), (SIZE, SIZE), interpolation=how)

        x = np.stack([plane(vol[:, :, z], cv2.INTER_AREA) for z in ids])
        x = torch.from_numpy((x - 0.5) / 0.5)[:, None]
        brain = np.stack([plane((vol[:, :, z] > 0).astype(np.float32), cv2.INTER_NEAREST) > 0.5 for z in ids])

        maps = []
        for batch in x.split(BATCH):
            encoded = self.vae.encode(batch.to(self.device))
            t = torch.zeros((len(batch), 1), device=self.device)
            moved = encoded + self.model(encoded, t)  # one Euler step over the whole time interval
            image = (self.vae.decode(moved) - self.vae.decode(encoded)).abs().mean(dim=1).cpu().numpy()
            latent = (moved - encoded).abs().mean(dim=1).cpu().numpy()
            maps += [_blend(i, z) for i, z in zip(image, latent)]
        maps = np.stack(maps).astype(np.float32) * brain
        return Bank(maps=maps, slice_ids=ids.astype(np.int32), brain=brain.astype(np.uint8))


def _blend(image: np.ndarray, latent: np.ndarray) -> np.ndarray:
    image = gaussian_filter(np.clip(image, 0.0, 0.4) * 2.5, sigma=3.0)
    latent = gaussian_filter(np.clip(latent, 0.0, 0.4) * 2.5, sigma=1.0)
    latent = zoom(latent, SIZE / latent.shape[0], order=1, mode="mirror", grid_mode=True)
    return 0.5 * image + 0.5 * latent
