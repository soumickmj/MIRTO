"""Healthy NIfTI scans as training data for REFLECT.

`prepare_nifti_slices.py` writes the slices as image pairs in the folder layout that the authors' data set class reads, so that the
synthetic anomalies come from the authors' code (`MedicalDataLoader.py`).
"""

import cv2
import nibabel as nib
import numpy as np
from MedicalDataLoader import BraTS2021Dataset
from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform

SIZE = 256
IMAGE, MASK = "slice", "brainmask"


def slices(path, orientation):
    """(index, 8-bit axial slice) for every slice in which at least 1 % of the pixels are brain."""
    scan = nib.load(path)
    scan = scan.as_reoriented(ornt_transform(io_orientation(scan.affine), axcodes2ornt(orientation)))
    volume = np.maximum(np.nan_to_num(scan.get_fdata(dtype=np.float32)), 0)
    if not volume.any():
        return
    volume = np.clip(volume / np.percentile(volume[volume > 0], 99), 0, 1)
    height, width = volume.shape[1], volume.shape[0]  # after the turn by 90 degrees
    side = max(height, width)
    top, left = (side - height) // 2, (side - width) // 2
    for z in np.flatnonzero((volume > 0).mean(axis=(0, 1)) >= 0.01):
        square = np.zeros((side, side), np.float32)
        square[top:top + height, left:left + width] = np.rot90(volume[:, :, z])
        yield z, (cv2.resize(square, (SIZE, SIZE), interpolation=cv2.INTER_AREA) * 255).astype(np.uint8)


class NiftiHealthyDataset(BraTS2021Dataset):
    def __init__(self, cache_dir, **settings):
        super().__init__("train", rootdir=cache_dir, modality=IMAGE, **settings)
        if not self.image_paths:
            raise FileNotFoundError(f"no slices in {cache_dir}: run prepare_nifti_slices.py first")
        self.image_paths.sort()
        self.mask_paths = [p[:-len(f"{IMAGE}.png")] + f"{MASK}.png" for p in self.image_paths]

    def generate_random_walk_contour(self, initial_mask, max_objects=4):
        if not initial_mask.any():  # a small brain area can vanish at latent resolution, and the walk needs a starting point
            return np.zeros((self.embedding_dim, self.embedding_size, self.embedding_size), np.uint8)
        return super().generate_random_walk_contour(initial_mask, max_objects)
