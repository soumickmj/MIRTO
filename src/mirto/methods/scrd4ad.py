"""SCRD4AD: reverse distillation in which a decoder learns to rebuild the features of a Wide ResNet-50 encoder for healthy
slices, with learnt weights for the three feature scales. The anomaly map is the sum of the cosine distances over the scales.

Li et al., "Scale-Aware Contrastive Reverse Distillation for Unsupervised Medical Anomaly Detection", ICLR 2025,
arXiv:2503.13828, https://github.com/MedAITech/SCRD4AD
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from scipy.ndimage import gaussian_filter
from torch import nn

from .base import Bank, Method

SIZE = 256
SLICES = (0.2, 0.8)  # the method only looks at this part of the z range of the brain
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def convert(checkpoint: Path, out: Path) -> None:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    Path(out).mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in state.items()}, str(Path(out) / "model.safetensors"))


def model_input(plane: np.ndarray) -> torch.Tensor:
    """Slice to 8-bit grey levels between its minimum and maximum, then three ImageNet-normalised channels."""
    plane = plane.astype(np.float32)
    lo, hi = plane.min(), plane.max()
    grey = np.zeros(plane.shape, np.uint8) if hi == lo else ((plane - lo) / (hi - lo) * 255).astype(np.uint8)
    image = cv2.resize(np.stack([grey] * 3, axis=-1) / 255.0, (SIZE, SIZE))
    return torch.from_numpy(((image - MEAN) / STD).transpose(2, 0, 1)).float()[None]


class Adapter(Method):
    def load(self) -> None:
        from models.de_resnet import de_wide_resnet50_2
        from models.rd4ad_mlp import RdadAtten
        from models.resnet import wide_resnet50_2

        class Network(RdadAtten):
            def __init__(self):
                # the parent constructor downloads ImageNet weights, which the checkpoint replaces anyway
                nn.Module.__init__(self)
                self.encoder, self.bn = wide_resnet50_2(pretrained=False)
                self.decoder = de_wide_resnet50_2(pretrained=False)
                self.pool = nn.AdaptiveMaxPool2d((1, 1))
                self.mlp = nn.Linear(2048, 3)

        self.net = Network()
        self.net.load_state_dict(load_file(str(self.weights / "model.safetensors")), strict=True)
        self.net.to(self.device).eval()

    def anomaly_map(self, plane: np.ndarray) -> np.ndarray:
        features, rebuilt, weights = self.net(model_input(plane).to(self.device))
        total = np.zeros((SIZE, SIZE))
        for scale, (f, r) in enumerate(zip(features, rebuilt, strict=True)):
            weight = weights[0, scale]
            distance = 1 - F.cosine_similarity(f * weight, r * weight)
            distance = F.interpolate(distance[:, None], size=(SIZE, SIZE), mode="bilinear", align_corners=True)
            total += distance[0, 0].cpu().numpy()
        return gaussian_filter(total, sigma=4)

    @torch.inference_mode()
    def run(self, t2: np.ndarray, extra: dict) -> Bank:
        depth = t2.shape[2]
        ids = np.arange(int(depth * SLICES[0]), int(depth * SLICES[1]), dtype=np.int64)
        maps = np.stack([self.anomaly_map(t2[:, :, k]).astype(np.float16) for k in ids]).astype(np.float32)
        lo, hi = float(maps.min()), float(maps.max())
        if hi > lo:
            maps = (maps - lo) / (hi - lo)
        maps = maps.astype(np.float16).astype(np.float32)  # half precision as in the study
        brain = np.stack([
            cv2.resize((t2[:, :, k] > 0).astype(np.uint8), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST) for k in ids
        ]).astype(bool)
        return Bank(maps, ids, brain)
