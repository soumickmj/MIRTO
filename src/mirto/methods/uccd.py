"""UCCD: a diffusion model conditioned on a contrastively pre-trained slice encoder rebuilds a healthy version of every
slice from a copy with simplex noise. The anomaly map is the absolute difference to the input, after brain-mask erosion and a
3-D median filter.

Patrício et al., "Unsupervised contrastive analysis for anomaly detection in brain MRIs via conditional diffusion models",
arXiv:2406.00772, 2025, https://github.com/CristianoPatricio/unsupervised-contrastive-cond-diff

The volume handling and the class ``Adapter`` are shared with cDDPM, on whose code the method builds.
"""
from __future__ import annotations

import sys
import types
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import timm
import torch
import torch.nn.functional as F
import torchio as tio
from safetensors.torch import load_file, save_file
from scipy.ndimage import binary_erosion, generate_binary_structure, median_filter

from .base import Bank, Method

SHAPE = (192, 192, 100)  # centre crop in plane and centre slices; the network works at half this resolution
SIDE = 256  # in-plane size of the maps
BUFFERS = ("sqrt_alphas_cumprod", "sqrt_one_minus_alphas_cumprod")


def convert(checkpoint: Path, out: Path) -> None:
    """Encoder, denoising network and noise schedule of a training checkpoint."""
    # a training checkpoint holds pickled settings, so only convert files from a trusted source
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    keep = {name: state[f"diffusion.{name}"] for name in BUFFERS}
    for key, value in state.items():
        if key.startswith("encoder."):
            keep["encoder." + key.removeprefix("encoder.").removeprefix("encoder.")] = value
        elif key.startswith("diffusion.model."):
            keep["unet." + key.removeprefix("diffusion.model.")] = value
    Path(out).mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in keep.items()}, str(Path(out) / "model.safetensors"))


def preprocess(t2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Smoothed, cropped, intensity-scaled volume and brain mask at 2 mm, both (96, 96, 50)."""
    image = sitk.GetImageFromArray(np.ascontiguousarray(t2.transpose(2, 1, 0), dtype=np.float32))
    image = sitk.CurvatureFlow(image, timeStep=0.125, numberOfIterations=3)
    smooth = sitk.GetArrayFromImage(image).transpose(2, 1, 0)
    subject = tio.Subject(
        vol=tio.ScalarImage(tensor=torch.from_numpy(smooth.copy())[None], affine=np.eye(4)),
        mask=tio.LabelMap(tensor=torch.from_numpy((t2 > 0).astype(np.float32))[None], affine=np.eye(4)),
    )
    subject = tio.Compose([
        tio.CropOrPad(SHAPE, padding_mode=0),
        tio.RescaleIntensity((0, 1), percentiles=(1, 99), masking_method="mask"),
        tio.Resample(2.0, image_interpolation="bspline"),
    ])(subject)
    return subject["vol"].data[0].float().numpy(), subject["mask"].data[0].numpy() > 0


def postprocess(diff: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Zero everything outside the eroded brain of each slice, then 5 x 5 x 5 median filter."""
    cross = generate_binary_structure(2, 1)
    for k in range(diff.shape[2]):
        diff[:, :, k] *= binary_erosion(mask[:, :, k], structure=cross, iterations=diff.shape[1] // 25)
    return median_filter(diff, size=(5, 5, 5))


def simplex_module():
    """The noise generator of the authors. numba only speeds it up, so plain Python is used when it is absent."""
    try:
        import numba  # noqa: F401
    except ImportError:
        stub = types.ModuleType("numba")
        stub.njit = lambda *args, **kwargs: args[0] if args and callable(args[0]) else (lambda function: function)
        stub.prange = range
        sys.modules["numba"] = stub
    from src.utils import generate_noise

    return generate_noise


class Adapter(Method):
    encoder_name, condition_size = "resnet50", 128
    steps = (249, 499, 749)  # the three reconstructions are averaged
    mixed_precision = True  # the study ran this method in 16-bit mixed precision

    def load(self) -> None:
        from src.models.modules.OpenAI_Unet import UNetModel

        self.noise_module = simplex_module()
        state = load_file(str(self.weights / "model.safetensors"))
        self.signal, self.sigma = (state.pop(name).to(self.device) for name in BUFFERS)
        self.encoder = timm.create_model(self.encoder_name, in_chans=1, num_classes=self.condition_size)
        self.unet = UNetModel(
            image_size=(SHAPE[0] // 2, SHAPE[1] // 2), in_channels=1, model_channels=128, out_channels=1,
            num_res_blocks=3, attention_resolutions=(3, 6, 12), dropout=0, channel_mult=[1, 2, 2], conv_resample=True,
            dims=2, num_classes=self.condition_size, use_checkpoint=False, use_fp16=True, num_heads=1,
            num_head_channels=64, num_heads_upsample=-1, use_scale_shift_norm=True, resblock_updown=True,
            use_new_attention_order=True, use_spatial_transformer=False, transformer_depth=1,
        )
        for prefix, net in (("encoder.", self.encoder), ("unet.", self.unet)):
            part = {k.removeprefix(prefix): state.pop(k) for k in list(state) if k.startswith(prefix)}
            net.load_state_dict(part, strict=True)
            net.to(self.device).eval()
        if state:
            raise KeyError(f"unused weights: {sorted(state)[:5]}")

    def noise(self, shape: torch.Size) -> torch.Tensor:
        """One simplex pattern, the same for all slices."""
        return self.noise_module.gen_noise(types.SimpleNamespace(noisetype="simplex"), shape).to(self.device)

    def reconstruct(self, slices: torch.Tensor) -> torch.Tensor:
        """``slices``: (D, 1, 96, 96) in [0, 1]. One denoising step per entry of ``steps``."""
        mixed = self.mixed_precision and self.device.type == "cuda"
        with torch.autocast("cuda", dtype=torch.float16) if mixed else nullcontext():
            condition = self.encoder(slices)
            total = torch.zeros_like(slices)
            for step in self.steps:
                noisy = self.signal[step] * (slices * 2 - 1) + self.sigma[step] * self.noise(slices.shape)
                t = torch.full((len(slices),), step, dtype=torch.long, device=self.device)
                total += (self.unet(noisy, t, cond=condition) + 1) * 0.5
        return total / len(self.steps)

    def residual(self, t2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Filtered absolute difference and brain mask, both (96, 96, 50)."""
        np.random.seed(self.seed)  # the noise generator draws its seeds from NumPy
        torch.manual_seed(self.seed)
        volume, mask = preprocess(t2)
        slices = torch.from_numpy(volume).permute(2, 0, 1)[:, None].to(self.device)
        rebuilt = self.reconstruct(slices)[:, 0].permute(1, 2, 0).cpu().numpy()
        return postprocess(np.abs(volume - rebuilt), mask), mask

    def bank(self, diff: np.ndarray, mask: np.ndarray) -> Bank:
        """Bring the two trailing axes to 256 x 256; the first axis numbers the maps."""
        def resize(volume, mode):
            return F.interpolate(torch.from_numpy(volume)[:, None], size=(SIDE, SIDE), mode=mode)[:, 0].numpy()

        maps = resize(np.ascontiguousarray(diff, dtype=np.float32), "bilinear")
        brain = resize(np.ascontiguousarray(mask, dtype=np.float32), "nearest") > 0
        return Bank(maps, np.arange(len(maps), dtype=np.int64), brain)

    @torch.inference_mode()
    def run(self, t2: np.ndarray, extra: dict) -> Bank:
        diff, mask = self.residual(t2)
        return self.bank(diff.transpose(2, 0, 1), mask.transpose(2, 0, 1))  # slices first
