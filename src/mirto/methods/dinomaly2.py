"""Dinomaly2: a frozen DINOv2 encoder with registers feeds a noisy bottleneck and a transformer decoder that was trained to
reproduce the encoder features of healthy brain slices. The anomaly map is the cosine distance between the two.

Guo et al., "One Dinomaly2 Detect Them All: A Unified Framework for Full-Spectrum Unsupervised Anomaly Detection",
arXiv:2510.17611, 2025, https://github.com/guojiajeremy/Dinomaly2
"""
from __future__ import annotations

import os
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn

from .base import Bank, Method

CROP, SIZE, BATCH = 280, 256, 16
DIM, HEADS, BOTTLENECK, DEPTH = 384, 6, 256, 8
TARGET_LAYERS = [2, 3, 4, 5, 6, 7, 8, 9]
GROUPS = [[0, 1, 2, 3], [4, 5, 6, 7]]
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def convert(checkpoint: Path, out: Path) -> None:
    """Training checkpoint to ``out/model.safetensors``. It holds the encoder too, so no backbone file is needed."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
    Path(out).mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in state.items()}, str(Path(out) / "model.safetensors"))


def normalise(plane: np.ndarray) -> np.ndarray:
    """Slice to [0, 1] between the 0.5 and 99.5 percentiles of its non-zero voxels."""
    inside = plane[plane > 0]
    if not inside.size:
        return np.zeros_like(plane)
    lo, hi = np.percentile(inside, 0.5), np.percentile(inside, 99.5)
    if hi <= lo:
        lo, hi = inside.min(), inside.max()
    if hi <= lo:
        return np.zeros_like(plane)
    return np.clip((plane - lo) / (hi - lo), 0.0, 1.0)


def model_input(plane: np.ndarray) -> np.ndarray:
    image = cv2.resize(normalise(plane), (CROP, CROP), interpolation=cv2.INTER_LINEAR)
    image = (np.repeat(image[:, :, None], 3, axis=2) - MEAN) / STD
    return image.transpose(2, 0, 1).astype(np.float32)


def smoothing_kernel(size: int = 5, sigma: float = 4.0) -> torch.Tensor:
    x = torch.arange(size).float() - (size - 1) / 2
    kernel = torch.exp(-(x[None, :] ** 2 + x[:, None] ** 2) / (2 * sigma**2))
    return (kernel / kernel.sum())[None, None]


class Adapter(Method):
    def load(self) -> None:
        os.environ.setdefault("XFORMERS_DISABLED", "1")  # the study ran without xFormers
        from dinov2.models.vision_transformer import vit_small
        from models.uad import Dinomaly
        from models.vision_transformer import Block, LinearAttention2

        encoder = vit_small(patch_size=14, img_size=518, block_chunks=0, init_values=1e-8, num_register_tokens=4,
                            interpolate_antialias=False, interpolate_offset=0.1)
        bottleneck = nn.ModuleList([
            nn.Sequential(nn.Linear(DIM, BOTTLENECK), nn.Dropout(0.4)),
            nn.Sequential(nn.Linear(BOTTLENECK, DIM * 4), nn.GELU(), nn.Dropout(0.4), nn.Linear(DIM * 4, DIM),
                          nn.Dropout(0.4)),
        ])
        decoder = nn.ModuleList([
            Block(dim=DIM, num_heads=HEADS, mlp_ratio=4.0, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-8),
                  attn=partial(LinearAttention2, eps=1e-8))
            for _ in range(DEPTH)
        ])
        self.net = Dinomaly(encoder=encoder, bottleneck=bottleneck, decoder=decoder, target_layers=TARGET_LAYERS,
                            remove_class_token=False, fuse_layer_encoder=GROUPS, fuse_layer_decoder=GROUPS,
                            context_aware_recenter=True)
        self.net.load_state_dict(load_file(str(self.weights / "model.safetensors")), strict=True)
        self.net.to(self.device).eval()
        self.kernel = smoothing_kernel().to(self.device)

    def anomaly_maps(self, images: np.ndarray) -> np.ndarray:
        encoded, decoded = self.net(torch.from_numpy(images).to(self.device))
        distances = [
            F.interpolate((1 - F.cosine_similarity(e, d))[:, None], size=(CROP, CROP), mode="bilinear",
                          align_corners=True)
            for e, d in zip(encoded, decoded, strict=True)
        ]
        amap = torch.cat(distances, dim=1).mean(dim=1, keepdim=True)
        amap = F.conv2d(amap, self.kernel, padding=self.kernel.shape[-1] // 2)
        return F.interpolate(amap, size=SIZE, mode="nearest")[:, 0].cpu().numpy()

    @torch.inference_mode()
    def run(self, t2: np.ndarray, extra: dict) -> Bank:
        volume = np.asarray(t2, np.float32)
        depth = volume.shape[2]
        maps = np.empty((depth, SIZE, SIZE), np.float32)
        for start in range(0, depth, BATCH):
            stop = min(start + BATCH, depth)
            maps[start:stop] = self.anomaly_maps(np.stack([model_input(volume[:, :, k]) for k in range(start, stop)]))
        brain = np.stack([
            cv2.resize((volume[:, :, k] > 0).astype(np.uint8), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
            for k in range(depth)
        ]).astype(bool)
        return Bank(maps, np.arange(depth, dtype=np.int64), brain)
