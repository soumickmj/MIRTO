"""Raw anomaly score to z': how unusual a value is among healthy brain voxels, in standard deviations of a normal distribution.

One table per method, made from the healthy voxels (more than 10 mm from any label) of 24 BraTS 2020 validation scans. The same
24 scans gave the thresholds for a mean false-positive volume of 5, 10, 20 and 40 cm3. Neither transfers perfectly to another
scanner: check them on scans of your own before you read anything into a volume.
"""
from __future__ import annotations

import json
import math
from functools import cache
from pathlib import Path

import numpy as np

from .io import InputError

DATA = Path(__file__).resolve().parents[1] / "data"
BUDGETS = (5, 10, 20, 40)
PER_SCAN = {"uccd", "cddpm"}  # these two are also centred and scaled inside each scan


TABLES = DATA / "calibration"


@cache
def _table(method: str, folder: Path):
    with np.load(folder / f"{method}.npz") as f:
        lut, lo, hi = f["lut"], float(f["lo"]), float(f["hi"])
    return lut, np.linspace(lo, hi, len(lut) + 1)


@cache
def thresholds(folder: Path = TABLES) -> dict[str, dict[str, float]]:
    return json.loads((folder / "thresholds.json").read_text())


def calibrate(method: str, amap: np.ndarray, valid: np.ndarray, folder: Path = TABLES) -> np.ndarray:
    """z' map, NaN outside ``valid`` (brain and field of view of the method)."""
    lut, edges = _table(method, folder)
    z = lut[np.clip(np.searchsorted(edges, amap, side="right") - 1, 0, len(lut) - 1)].astype(np.float32)
    if method in PER_SCAN:
        x = z[valid]
        x = x[x <= np.quantile(x, 0.95)]
        centre = np.median(x)
        z = (z - centre) / (1.4826 * np.median(np.abs(x - centre)))
    return np.where(valid, z, np.nan).astype(np.float32)


def fit(method: str, maps: list[tuple[np.ndarray, np.ndarray]], folder: Path, bins: int = 2**16) -> dict[str, float]:
    """Table and thresholds from scans of healthy people. ``maps``: (raw map, valid voxels) per scan, 1 mm voxels."""
    from scipy.stats import norm

    values = [m[v] for m, v in maps]
    if all(x.max() == x.min() for x in values):
        raise InputError("the maps of this network are empty (the same value everywhere). It has not learnt enough: train longer")
    low, high = min(0.0, *(float(x.min()) for x in values)), max(float(x.max()) for x in values) * (1 + 1e-6)
    counts = sum(np.histogram(x, bins, (low, high))[0] for x in values).astype(float)
    total = counts.sum()
    above = (total - np.cumsum(counts) + 0.5 * counts) / total  # mid-rank share of healthy voxels with a higher value
    lut = norm.isf(np.clip(above, 0.5 / total, 1 - 0.5 / total)).astype(np.float32)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / f"{method}.npz", lut=lut, lo=low, hi=high)
    z = np.sort(np.concatenate([calibrate(method, m, v, folder)[v] for m, v in maps]))[::-1]
    cuts = {str(b): math.ceil(float(z[min(b * 1000 * len(maps), len(z) - 1)]) * 1000) / 1000 for b in BUDGETS}  # never above the budget
    (folder / "thresholds.json").write_text(json.dumps({method: cuts}, indent=1) + "\n")
    return cuts
