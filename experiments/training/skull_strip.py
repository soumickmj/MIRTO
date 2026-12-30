"""Skull-strip a folder of raw scans with HD-BET, to train on them. The scans keep their own grid; nothing is registered.

    python skull_strip.py --input healthy_raw --output healthy

Runs in a Python installation of MIRTO or in its container image. The volumes are written in the array order in which MIRTO shows them
to the networks.
"""
import argparse
from pathlib import Path

from mirto.core.io import find_scans
from mirto.inference.infer import pick_device
from mirto.training import strip

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="folder with scans: NIfTI files, or one subfolder per scan")
    parser.add_argument("--output", type=Path, required=True, help="folder for the skull-stripped scans")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    strip(find_scans(args.input), args.output, False, pick_device(args.device))
