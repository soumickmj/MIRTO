"""IterMask3D: a 3D U-Net fills in a masked region from noise, guided by the high frequencies of the image, and the mask is
shrunk step by step to the voxels that are still badly reconstructed. The anomaly map is the final squared error.

Liang et al., "IterMask3D: Unsupervised Anomaly Detection and Segmentation with Test-Time Iterative Mask Refinement in 3D
Brain MRI", arXiv:2504.04911, 2025. https://github.com/ZiyunLiang/IterMask3D
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from scipy.ndimage import binary_fill_holes, zoom
from scipy.optimize import curve_fit

from .base import Bank, Method

SIDE, OUT = 192, 256
STEPS = 100  # thresholds of the search: step i leaves about (100 - i) % of the brain masked
GAMMA = 0.01  # slope of the fitted threshold curve at which the final threshold is read
STOP = 0.01  # the refinement ends when the mask shrinks by less than this fraction
SCORE_MAX = 0.7964


def convert(checkpoint: Path, out: Path) -> None:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in state.items()}, str(out / "model.safetensors"))
    # The study divided all maps of a run by the largest squared error found in that run (BraTS 2020 T2 test set), which a
    # single scan cannot know. The constant was recovered once as the ratio between unscaled maps and the maps of the study.
    (out / "config.json").write_text(json.dumps({"score_max": SCORE_MAX}, indent=1) + "\n")


def prepare(t2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Image in [0, 1], its high-pass filtered version and the brain mask, each 192 x 192 x 192 float32."""
    img = t2.astype(np.float32)
    mask = binary_fill_holes(img != 0).astype(np.float32)
    factors = [SIDE / s for s in img.shape]
    img = zoom(img, factors, order=1)
    mask = (zoom(mask, factors, order=0) > 0.5).astype(np.float32)

    inside = img[mask > 0]
    if not inside.size:
        raise ValueError("the volume is empty")
    lo, hi = np.percentile(inside, 1), np.percentile(inside, 99)
    if hi <= lo:
        lo, hi = inside.min(), inside.max()
    if hi <= lo:
        hi = lo + 1.0
    img = (np.clip((img - lo) / (hi - lo), 0.0, 1.0) * (mask > 0)).astype(np.float32)

    # high-pass: inside a radius of 15 in k-space the amplitude is set to one and the phase is kept
    k = np.fft.fftshift(np.fft.fftn(img.astype(np.float64)))
    x, y, z = np.ogrid[:SIDE, :SIDE, :SIDE]
    high = np.sqrt((x - SIDE // 2) ** 2 + (y - SIDE // 2) ** 2 + (z - SIDE // 2) ** 2) >= 15
    k = np.where(high, np.abs(k), 1.0) * np.exp(1j * np.angle(k))
    highfreq = np.real(np.fft.ifftn(np.fft.ifftshift(k))).astype(np.float32)
    return img, highfreq, mask


def final_threshold(thresholds: np.ndarray) -> float:
    """Fit a * tan(b * step) to the threshold of every step and take the first step where its slope exceeds GAMMA."""
    above = np.flatnonzero(thresholds > 10)
    n = int(above[0]) if above.size else STEPS
    steps = np.arange(1, STEPS + 1, dtype=np.float32)
    (a, b), _ = curve_fit(lambda t, a, b: a * np.tan(b * t), steps[:n], thresholds[:n], p0=np.float32([1.0, 0.01]),
                          maxfev=500000)
    true, fitted = thresholds[:80], a * np.tan(b * steps[:80])
    r2 = 1 - np.sum((true - fitted) ** 2) / np.sum((true - np.mean(true)) ** 2)
    if r2 < 0.85:  # poor fit: use the smoothed finite differences of the thresholds themselves
        diff = torch.from_numpy(np.diff(thresholds, prepend=np.float32(0)))
        slope = torch.stack([diff[max(0, i - 2) : i + 3].mean() for i in range(STEPS)])
    else:
        slope = torch.from_numpy(np.asarray(a * b * (1 / np.cos(b * steps)) ** 2, np.float32))
    return float(thresholds[int(torch.argmax((slope > GAMMA).float()))])


class Adapter(Method):
    def load(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()):  # the upstream network prints while it is built
            from Nets.unet3d import UNET3D

            self.model = UNET3D(in_channels=2)
        self.model.load_state_dict(load_file(str(self.weights / "model.safetensors")))
        self.model.to(self.device).eval()
        self.score_max = json.loads((self.weights / "config.json").read_text())["score_max"]

    @torch.no_grad()
    def run(self, t2: np.ndarray, extra: dict) -> Bank:
        torch.manual_seed(self.seed)
        img, highfreq, brain = (torch.from_numpy(v)[None, None].to(self.device) for v in prepare(t2))

        def error(mask):
            noise = torch.randn_like(img)
            masked = (1 - mask) * img + mask * noise
            return (img - self.model(torch.cat((masked, highfreq), 1))) ** 2 * brain

        # search: keep only the worst reconstructed part masked, a little less at every step
        err = error(brain)
        foreground, thresholds = brain.sum(), []
        for i in range(1, STEPS + 1):
            k = torch.clamp(brain.numel() - foreground * (1 - 0.01 * i), min=1)
            thresholds.append(torch.kthvalue(err.flatten(), int(k)).values)
            if i < STEPS:
                err = error((err > thresholds[-1]).float())
        threshold = final_threshold(torch.stack(thresholds).cpu().numpy())

        # refinement: start again from the whole brain with the fixed threshold
        mask, err = brain, error(brain)
        while True:
            new = (err > threshold).float()
            ratio = float((mask.sum() - new.sum()) / mask.sum())
            if not ratio >= STOP:  # also stops on an empty mask (nan)
                break
            mask, err = new, error(new)

        heat = (err[0, 0] / self.score_max).cpu().numpy()
        maps = np.stack([zoom(heat[:, :, k], OUT / SIDE, order=1) for k in range(SIDE)]).astype(np.float32)
        return Bank(maps=maps, slice_ids=np.arange(SIDE, dtype=np.int32))
