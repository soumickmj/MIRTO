"""Cut skull-stripped healthy scans into the slices that `train_REFLECT.py --dataset NIFTI` reads. Run it once per data set.

    python prepare_nifti_slices.py --raw-dir healthy --cache-dir slices
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from NiftiDataLoader import IMAGE, MASK, slices

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, required=True, help="folder with skull-stripped .nii.gz scans")
    parser.add_argument("--cache-dir", type=Path, required=True, help="new folder for the slices")
    parser.add_argument("--orientation", default="RPS", help="array axes before slicing; RPS is what mirto shows the network")
    args = parser.parse_args()

    scans = sorted(args.raw_dir.glob("*.nii.gz"))
    if not scans:
        parser.error(f"no .nii.gz files in {args.raw_dir}")
    out = args.cache_dir / "train"
    if out.exists() and any(out.iterdir()):
        parser.error(f"{out} already holds slices: name another folder")
    out.mkdir(parents=True, exist_ok=True)

    count = 0
    for i, scan in enumerate(scans, 1):
        for z, image in slices(scan, args.orientation):
            stem = f"{scan.name.removesuffix('.nii.gz')}-{z:03d}"
            for name, picture in ((IMAGE, image), (MASK, (image > 0).astype(np.uint8) * 255)):
                if not cv2.imwrite(str(out / f"{stem}-{name}.png"), picture):
                    raise OSError(f"could not write to {out}")
            count += 1
        print(f"{i}/{len(scans)} {scan.name}: {count} slices so far", flush=True)
