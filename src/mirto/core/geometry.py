"""Bring the maps of every method back to the common grid.

Common grid: SRI24, 240 x 240 x 155 voxels of 1 mm, axes LPS (the array order of the BraTS files). Methods are given this grid
with z cropped to the brain. They return maps in their own axis order, crop and resolution. The transforms below are the ones
the MIRTO study fitted against the reference masks and fixed before scoring; reading a map with the wrong one is the error
that the registration gate of the protocol was built to catch.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import zoom

SHAPE = (240, 240, 155)
# per axis of the canonical (z, x, y) grid: axis of the map, first canonical voxel, number of canonical voxels, reversed
_CROPPED = {"uccd": (0, 1, 2), "cddpm": (2, 0, 1)}  # centre 100 slices, centre 192 x 192 in plane
_RESIZED = {"scrd4ad", "dinomaly2", "madad"}  # 240 -> 256 resize, slices named by slice_ids


def crop_to_brain(brain: np.ndarray) -> tuple[int, int]:
    """First and one past the last z that holds brain."""
    z = np.flatnonzero(brain.any(axis=(0, 1)))
    if not z.size:
        raise ValueError("the brain mask is empty")
    return int(z[0]), int(z[-1]) + 1


def _coords(n: int, size: int, start: int, length: int, reverse: bool):
    x = np.arange(n, dtype=np.float64)
    c = (x - start + 0.5) * size / length - 0.5
    inside = (x >= start) & (x < start + length)
    return np.clip((size - 1) - c if reverse else c, 0, size - 1), inside


def _resample(maps: np.ndarray, spec, shape, order: int = 1) -> np.ndarray:
    v = np.ascontiguousarray(maps.transpose([s[0] for s in spec])).astype(np.float32)
    for j in range(3):
        c, inside = _coords(shape[j], v.shape[j], *spec[j][1:])
        if order == 0:
            v = np.take(v, np.rint(c).astype(int), axis=j)
        else:
            lo = np.floor(c).astype(int)
            hi = np.minimum(lo + 1, v.shape[j] - 1)
            along = [-1 if k == j else 1 for k in range(3)]
            w = (c - lo).astype(np.float32).reshape(along)
            v = np.take(v, lo, axis=j) * (1 - w) + np.take(v, hi, axis=j) * w
        v = v * inside.reshape([-1 if k == j else 1 for k in range(3)])
    return v


def z_shift(bank_brain: np.ndarray, brain: np.ndarray) -> int:
    """Slice offset of a map stack that starts at an unknown z: best correlation of the brain area per slice."""
    pb = bank_brain.reshape(len(bank_brain), -1).sum(1).astype(float)
    pc = brain.reshape(len(brain), -1).sum(1).astype(float)
    s_len, n = len(pb), len(pc)
    best = (-2.0, 0)
    for s in range(-15, n - s_len + 16):
        x = np.zeros(n)
        lo, hi = max(s, 0), min(s + s_len, n)
        if hi - lo < s_len // 2:
            continue
        x[lo:hi] = pb[lo - s : hi - s]
        a, c = x - x.mean(), pc - pc.mean()
        d = math.sqrt((a * a).sum() * (c * c).sum())
        r = (a * c).sum() / d if d else -1
        if r > best[0]:
            best = (r, s)
    return best[1]


def _in_plane(maps: np.ndarray, how: str) -> np.ndarray:
    size, x = maps.shape[-1], np.arange(240, dtype=np.float64)
    c = (x + 0.5) * size / 240 - 0.5 if how == "resize" else x + (size - 240) / 2
    lo = np.clip(np.floor(c).astype(int), 0, size - 1)
    hi = np.clip(lo + 1, 0, size - 1)
    w = (c - np.floor(c)).astype(np.float32)
    a = maps[..., lo, :] * (1 - w)[:, None] + maps[..., hi, :] * w[:, None]
    return a[..., :, lo] * (1 - w) + a[..., :, hi] * w


def _by_slice(planes: np.ndarray, ids: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    out, seen = np.zeros((n, *planes.shape[1:]), np.float32), np.zeros(n, bool)
    ok = (ids >= 0) & (ids < n)
    out[ids[ok]], seen[ids[ok]] = planes[ok], True
    return out, seen


def to_common_grid(method: str, bank, brain: np.ndarray, z0: int) -> tuple[np.ndarray, np.ndarray]:
    """Map and field of view on the common grid.

    ``brain`` is the mask on the cropped grid (240, 240, Z) the method was given, ``z0`` the start of that crop.
    """
    canon = brain.transpose(2, 0, 1)
    n, maps = canon.shape[0], np.nan_to_num(np.asarray(bank.maps, np.float32))
    if method in _CROPPED:
        start = math.ceil((n - 100) / 2) if n >= 100 else -math.ceil((100 - n) / 2)
        z, a, b = _CROPPED[method]
        spec = [(z, start, 100, False), (a, 24, 192, False), (b, 24, 192, False)]
        amap = _resample(maps, spec, canon.shape)
        fov = _resample(np.ones_like(maps), spec, canon.shape, 0) > 0.5
    elif method == "reflect":  # stored in RAS, rotated by 90 degrees; only slices with brain are present
        s = z_shift(bank.brain > 0 if bank.brain is not None else maps != maps.min(), canon)
        spec = [(0, s, len(maps), False), (2, 0, 240, True), (1, 0, 240, True)]
        amap = _resample(maps, spec, canon.shape)
        fov = _resample(np.ones_like(maps), spec, canon.shape, 0) > 0.5
    elif method == "anomalydino":
        spec = [(0, 0, n, False), (1, 0, 240, False), (2, 0, 240, False)]
        amap, fov = _resample(maps, spec, canon.shape), np.ones(canon.shape, bool)
    elif method == "itermask3d":  # the z axis was resized as well
        amap = zoom(_in_plane(maps, "resize"), (n / len(maps), 1, 1), order=1)[:n].astype(np.float32)
        amap = np.pad(amap, ((0, n - len(amap)), (0, 0), (0, 0)))
        fov = np.ones(canon.shape, bool)
    elif method in _RESIZED or method == "strega":
        amap, seen = _by_slice(_in_plane(maps, "pad" if method == "strega" else "resize"), bank.slice_ids.astype(int), n)
        fov = np.broadcast_to(seen[:, None, None], canon.shape)
    elif maps.shape == canon.shape:  # already on the common grid, in (z, x, y) order; NaN outside the field of view
        amap, fov = maps, np.isfinite(bank.maps)
    else:
        raise KeyError(f"no geometry is defined for {method}")

    def full(v, dtype):
        out = np.zeros(SHAPE, dtype)
        out[:, :, z0 : z0 + n] = v.transpose(1, 2, 0)
        return out

    return full(amap, np.float32), full(fov & canon, bool)
