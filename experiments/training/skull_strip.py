"""Skull-strip a folder of raw scans with HD-BET, to train on them. The scans keep their own grid; nothing is registered.

    python skull_strip.py --input healthy_raw --output healthy

Runs in a Python installation of MIRTO or in its container image.
"""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from mirto.core.preprocess import brain_masks

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="folder with .nii.gz scans")
    parser.add_argument("--output", type=Path, required=True, help="folder for the skull-stripped scans")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    files = sorted(args.input.glob("*.nii.gz"))
    if not files:
        parser.error(f"no .nii.gz files in {args.input}")
    args.output.mkdir(parents=True, exist_ok=True)
    scans = [nib.load(file) for file in files]
    for file, scan, mask in zip(files, scans, brain_masks(scans, args.device)):
        nib.save(nib.Nifti1Image(np.asarray(scan.dataobj, np.float32) * mask, scan.affine), args.output / file.name)
        print(f"{file.name}: brain of {mask.sum() * np.prod(scan.header.get_zooms()[:3]) / 1000:.0f} cm3")
