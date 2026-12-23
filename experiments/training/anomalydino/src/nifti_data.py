"""
Minimal NIfTI helpers for brain-MRI anomaly detection with AnomalyDINO.

Kept deliberately small and self-contained so the original AnomalyDINO code
(`src/detection.py`, `src/backbones.py`, ...) stays untouched. The DINOv2
backbone expects natural-image-like inputs (HxWx3, uint8, 0-255), so every MRI
slice is robustly min-max normalised and the single grey channel is replicated
to 3 channels. This is the "single-input" rule: one modality per volume, NOT a
stack of modalities as channels.
"""

import os
import numpy as np
import nibabel as nib
import cv2


def load_volume(path):
    """Load a NIfTI volume as a float32 numpy array (H, W, D)."""
    img = nib.load(path)
    return np.asanyarray(img.get_fdata(), dtype=np.float32), img.affine


def list_volume_paths(raw_dir):
    """Return sorted list of *.nii.gz files directly inside `raw_dir`."""
    return sorted(
        os.path.join(raw_dir, f)
        for f in os.listdir(raw_dir)
        if f.endswith(".nii.gz")
    )


def normalize_slice(slice2d, p_low=0.5, p_high=99.5):
    """Robust per-slice min-max normalisation to [0, 1] (float32).

    Uses percentiles to be robust to outliers and modality-agnostic
    (works for z-scored MOOD/IXI as well as raw-intensity BraTS).
    """
    s = slice2d.astype(np.float32)
    finite = s[np.isfinite(s)]
    if finite.size == 0:
        return np.zeros_like(s)
    lo, hi = np.percentile(finite, [p_low, p_high])
    if hi <= lo:
        lo, hi = float(finite.min()), float(finite.max())
        if hi <= lo:
            return np.zeros_like(s)
    s = np.clip((s - lo) / (hi - lo), 0.0, 1.0)
    return s


def slice_to_rgb(slice2d, size=256):
    """Normalise a 2D MRI slice and return a (size, size, 3) uint8 RGB image.

    The single grey channel is replicated to 3 channels (single-input rule).
    """
    s = normalize_slice(slice2d)
    if s.shape != (size, size):
        s = cv2.resize(s, (size, size), interpolation=cv2.INTER_LINEAR)
    s = (s * 255.0).astype(np.uint8)
    return np.repeat(s[:, :, None], 3, axis=2)


def brain_mask_from_slice(slice2d, size=256, min_thr=0.02):
    """Boolean brain mask at (size, size) used for non-brain voxel zeroing.

    Uses Otsu thresholding on the robustly-normalised slice so the mask adapts
    to each modality/dataset: it works for hard-zero backgrounds (BraTS) as
    well as smooth non-zero backgrounds (MOOD/IXI). A small morphological
    close + open removes specks and fills holes. `min_thr` provides a floor so
    near-empty slices yield an (almost) empty mask instead of noise.
    """
    s = normalize_slice(slice2d)
    if s.shape != (size, size):
        s = cv2.resize(s, (size, size), interpolation=cv2.INTER_LINEAR)
    u8 = (s * 255.0).astype(np.uint8)
    otsu_t, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(otsu_t / 255.0, min_thr)
    mask = (s > thr).astype(np.uint8)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask.astype(bool)


def resize_mask(mask2d, size=256):
    """Nearest-neighbour resize of a binary mask to (size, size) uint8 {0,1}."""
    m = (np.asarray(mask2d) > 0).astype(np.uint8)
    if m.shape != (size, size):
        m = cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST)
    return (m > 0).astype(np.uint8)


def axial_slice_indices(depth, stride=1, central_fraction=1.0):
    """Indices along the axial (last) axis, optionally keeping a central band."""
    if central_fraction < 1.0:
        margin = int(round(depth * (1.0 - central_fraction) / 2.0))
        rng = range(margin, depth - margin)
    else:
        rng = range(depth)
    return list(rng)[::stride]
