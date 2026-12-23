"""What every method adapter provides: one class ``Adapter`` per file, which turns a prepared T2 volume into a ``Bank``."""
from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass
class Bank:
    """Anomaly maps of one scan as the method itself produces them, before they are brought to the common grid."""

    maps: np.ndarray  # float32, in the axis order of the method
    slice_ids: np.ndarray | None = None  # index of every map on the z axis of the volume the method was given
    brain: np.ndarray | None = None  # brain masks on the grid of ``maps``


class Method(ABC):
    """One method. ``weights`` is the folder of this method, ``upstream`` the source tree of its authors."""

    seed = 42

    def __init__(self, weights: Path, upstream: Path, device: torch.device):
        self.weights, self.upstream, self.device = Path(weights), Path(upstream), device
        # each method runs in its own process, so the module names of the upstream trees cannot collide
        sys.path.insert(0, str(upstream))
        self.load()

    @abstractmethod
    def load(self) -> None:
        """Build the network and load the weights."""

    @abstractmethod
    def run(self, t2: np.ndarray, extra: dict) -> Bank:
        """``t2``: float64 (240, 240, Z), LPS, 1 mm, background 0, z cropped to the brain.

        ``extra`` holds further inputs on the same grid, for example ``tissue`` (FSL FAST labels) for StRegA, and ``z0``, the slice of the atlas at which ``t2`` starts.
        """
