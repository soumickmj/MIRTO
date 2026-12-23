"""AnomalyDINO: DINOv2 patch features of every axial slice are compared with a memory bank of features from healthy brains.
The anomaly map is the cosine distance of each patch to its nearest neighbour in the bank; nothing is trained.

Damm et al., "AnomalyDINO: Boosting Patch-based Few-shot Anomaly Detection with DINOv2", WACV 2025, arXiv:2405.14529,
https://github.com/dammsi/AnomalyDINO (backbone: https://github.com/facebookresearch/dinov2)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import load_file, save_file
from scipy.ndimage import gaussian_filter

from .base import Bank, Method

SIZE, PATCH = 256, 14
GRID = SIZE // PATCH  # the slice is cropped at the bottom and right to a multiple of the patch size
BATCH, CHUNK = 16, 100_000
BACKBONE_FILE = "dinov2_vits14.safetensors"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def convert(checkpoint: Path, out: Path, backbone: Path | None = None) -> None:
    """Memory bank (FAISS flat index) to ``out/model.safetensors``; needs ``faiss``, which running the method does not.

    ``backbone`` is the published DINOv2 ViT-S/14 state dict, written to the shared backbone folder.
    """
    import faiss

    index = faiss.read_index(str(checkpoint))
    bank = torch.from_numpy(index.reconstruct_n(0, index.ntotal).astype(np.float32))
    Path(out).mkdir(parents=True, exist_ok=True)
    save_file({"bank": bank.contiguous()}, str(Path(out) / "model.safetensors"))
    if backbone is not None:
        state = torch.load(backbone, map_location="cpu", weights_only=True)
        target = Path(out).parent / "backbones" / BACKBONE_FILE
        target.parent.mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous() for k, v in state.items()}, str(target))


def normalise(plane: np.ndarray) -> np.ndarray:
    """Slice to [0, 1] between its 0.5 and 99.5 percentiles (background included), at 256 x 256."""
    lo, hi = np.percentile(plane, [0.5, 99.5]).astype(np.float32)  # single precision, as in the study
    if hi <= lo:
        lo, hi = plane.min(), plane.max()
    if hi <= lo:
        out = np.zeros_like(plane)
    else:
        out = np.clip((plane - lo) / (hi - lo), 0.0, 1.0)
    return cv2.resize(out, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)


def brain_mask(image: np.ndarray) -> np.ndarray:
    """Otsu foreground of a normalised slice, closed and then opened."""
    otsu, _ = cv2.threshold((image * 255.0).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (image > max(otsu / 255.0, 0.02)).astype(np.uint8)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel).astype(bool)


class Adapter(Method):
    def load(self) -> None:
        os.environ.setdefault("XFORMERS_DISABLED", "1")  # the study ran without xFormers
        sys.path.insert(0, str(self.upstream.parent / "dinov2"))
        from dinov2.hub.backbones import dinov2_vits14

        self.net = dinov2_vits14(pretrained=False)
        self.net.load_state_dict(load_file(str(self.weights.parent / "backbones" / BACKBONE_FILE)), strict=True)
        self.net.to(self.device).eval()
        bank = load_file(str(self.weights / "model.safetensors"))["bank"].to(self.device)
        self.bank = torch.nn.functional.normalize(bank, dim=1)
        self.mean = torch.tensor(MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=self.device).view(1, 3, 1, 1)

    def distances(self, images: np.ndarray) -> np.ndarray:
        """uint8 slices (B, 256, 256) to cosine distances to the bank, (B, 18, 18)."""
        x = torch.from_numpy(images[:, : GRID * PATCH, : GRID * PATCH]).to(self.device).float().div(255)
        x = (x[:, None].expand(-1, 3, -1, -1) - self.mean) / self.std
        tokens = self.net.get_intermediate_layers(x)[0]
        query = torch.nn.functional.normalize(tokens.reshape(-1, tokens.shape[-1]), dim=1)
        best = torch.full((len(query),), -1.0, device=self.device)
        for part in self.bank.split(CHUNK):
            best = torch.maximum(best, (query @ part.t()).max(dim=1).values)
        return (1.0 - best).reshape(len(images), GRID, GRID).cpu().numpy()

    @torch.inference_mode()
    def run(self, t2: np.ndarray, extra: dict) -> Bank:
        volume = np.asarray(t2, np.float32)
        depth = volume.shape[2]
        slices = [normalise(volume[:, :, k]) for k in range(depth)]
        images = np.stack([(s * 255.0).astype(np.uint8) for s in slices])
        brain = np.stack([brain_mask(s) for s in slices])
        coarse = np.concatenate([self.distances(images[i : i + BATCH]) for i in range(0, depth, BATCH)])
        maps = np.empty((depth, SIZE, SIZE), np.float32)
        for k in range(depth):
            fine = cv2.resize(coarse[k], (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
            maps[k] = gaussian_filter(fine, sigma=4)
        maps[~brain] = 0.0
        return Bank(maps, np.arange(depth, dtype=np.int32), brain)
