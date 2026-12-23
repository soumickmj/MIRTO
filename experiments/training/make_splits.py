"""Folder layout, brain masks and split tables that UCCD and cDDPM read, from one folder of skull-stripped healthy scans.

    python make_splits.py uccd --healthy healthy --data data          # or: cddpm

A fifth of the scans is set aside for validation. The scans themselves are linked, not copied.
"""

import argparse
import random
from pathlib import Path

import nibabel as nib
import numpy as np

NAMES = {"uccd": "T2_IXI_all", "cddpm": "IXI_3T_15T_T2"}  # the names in the configuration files

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("method", choices=NAMES)
    parser.add_argument("--healthy", type=Path, required=True, help="folder with skull-stripped .nii.gz scans")
    parser.add_argument("--data", type=Path, required=True, help="folder to make; it becomes DATA_DIR")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    scans = sorted(args.healthy.resolve().glob("*.nii.gz"))
    if len(scans) < 2:
        parser.error(f"at least two .nii.gz files are needed in {args.healthy}")
    name = NAMES[args.method]
    root = (args.data / name if args.method == "cddpm" else args.data) / "Data"
    if root.exists():
        parser.error(f"{root} exists already: name another folder")
    for folder in ("splits", "Train/image", "Train/mask"):
        (root / folder).mkdir(parents=True)

    rows = []
    for scan in scans:
        (root / "Train/image" / scan.name).symlink_to(scan)
        image = nib.load(scan)
        nib.save(nib.Nifti1Image((np.asanyarray(image.dataobj) > 0).astype(np.uint8), image.affine), root / "Train/mask" / scan.name)
        rows.append(f"{scan.name.removesuffix('.nii.gz')},Train/image/{scan.name},Train/mask/{scan.name},,0,0")
    random.Random(args.seed).shuffle(rows)
    held_back = max(1, len(rows) // 5)
    # the code of the authors also asks for a test table; training does not use it
    for part, chosen in (("val_fold0", rows[:held_back]), ("test", rows[:held_back]), ("train_fold0", rows[held_back:])):
        lines = ["img_name,img_path,mask_path,seg_path,age,label", *chosen]
        (root / "splits" / f"{name}_{part}.csv").write_text("\n".join(lines) + "\n")
    print(f"{len(rows) - held_back} scans for training, {held_back} for validation. Now: export DATA_DIR={args.data.resolve()}")
