"""Test an installation: prepare one raw scan, run every method, compare with the results stored in data/check.

The scan is a healthy volunteer of the IXI dataset (CC BY-SA 3.0, https://brain-development.org/ixi-dataset/).
"""
from __future__ import annotations

import os
import tempfile
from functools import cache
from pathlib import Path

import nibabel as nib
import numpy as np

from mirto.core.calibration import DATA
from mirto.core.preprocess import AFFINE
from mirto.inference.infer import infer, pick_device, prepare_cases
from mirto.registry import select

FOLDER = DATA / "check"
STEP = 4  # every fourth voxel of the reference maps is stored
LIMIT, LIMIT_NOISE = 0.999, 0.8  # a CPU and a GPU draw different noise from the same seed


def _maps(output: Path, cards: list[dict]) -> dict[str, np.ndarray]:
    found = {}
    for card in cards:
        file = output / "case_001" / card["id"] / "map_sri24.nii.gz"
        if file.exists():
            found[card["id"]] = np.asarray(nib.load(file).dataobj)[::STEP, ::STEP, ::STEP]
    return found


@cache
def _reference(file: str) -> dict[str, np.ndarray]:
    if not Path(file).exists():
        return {}
    with np.load(file) as f:
        return dict(f)


def check(names: list[str], device: str = "auto", output: Path | None = None) -> int:
    asked, device = select(names), pick_device(device)
    cards = [c for c in asked if set(c["needs"]) <= {"t2", "tissue"}]  # the stored scan is a T2
    here = Path.cwd() if os.access(Path.cwd(), os.W_OK) else None  # /tmp of a container may be too small
    with tempfile.TemporaryDirectory(prefix=".tmp-check-", dir=None if output else here) as tmp:
        output = Path(output or tmp)
        lines = [_raw_route(output / "raw", device)]
        infer([FOLDER / "t2_sri24.nii.gz"], output / "methods", cards, device, preprocessed=True)
        got = _maps(output / "methods", cards)
    for card in cards:
        key, limit = card["id"], LIMIT if card["random"].startswith("the same") else LIMIT_NOISE
        if "unit" in card:  # a yes/no mask jumps with small changes of its input: shown, not judged
            limit = 0
        want = _reference(card["reference"]).get(key)
        if key not in got:
            lines.append((False, f"{card['name']}: did not finish"))
        elif want is None:
            lines.append((True, f"{card['name']}: ran, no stored result to compare with"))
        else:
            same = np.array_equal(got[key], want)  # two empty masks have no correlation
            r = 1.0 if same else float(np.nan_to_num(np.corrcoef(got[key].ravel(), want.ravel())[0, 1]))
            lines.append((r >= limit, f"{card['name']}: correlation with the stored map {r:.4f} (at least {limit})"))
    lines += [(True, f"{card['name']}: not tested, it needs a second scan") for card in asked if card not in cards]
    print("\nResult of the check")
    for good, text in lines:
        print(f"  {'ok    ' if good else 'FAILED'}  {text}")
    return sum(not good for good, _ in lines)


def _raw_route(folder: Path, device: str) -> tuple[bool, str]:
    folder.mkdir(parents=True)
    cases = prepare_cases([FOLDER / "t2_raw.nii.gz"], folder, device, False, False, True)
    if not cases:
        return False, "preparing a raw scan: did not finish"
    got, want = next(iter(cases.values())).t2, np.asarray(nib.load(FOLDER / "t2_sri24.nii.gz").dataobj)
    dice = 2 * ((got > 0) & (want > 0)).sum() / ((got > 0).sum() + (want > 0).sum())
    r = np.corrcoef(got.ravel(), want.ravel())[0, 1]
    return bool(dice >= 0.97 and r >= 0.98), f"preparing a raw scan: brain overlap {dice:.3f} (at least 0.97), correlation {r:.3f} (at least 0.98)"


def record(raw: Path) -> None:
    """For maintainers: make the content of data/check from a raw scan, with every method that is installed."""
    FOLDER.mkdir(exist_ok=True)
    cards = select(["all"])
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        image = nib.load(raw)
        data = np.asarray(image.dataobj)
        clean = nib.Nifti1Image(np.rint(data).astype(np.int16), image.affine)
        nib.save(clean, FOLDER / "t2_raw.nii.gz")
        (tmp / "raw").mkdir()
        p = prepare_cases([FOLDER / "t2_raw.nii.gz"], tmp / "raw", pick_device("auto"), False, False, False)["case_001"]
        t2 = np.where(p.brain, np.maximum(np.rint(p.t2), 1), 0)
        nib.save(nib.Nifti1Image(t2.astype(np.int16), AFFINE), FOLDER / "t2_sri24.nii.gz")
        if infer([FOLDER / "t2_sri24.nii.gz"], tmp / "methods", cards, preprocessed=True):
            raise RuntimeError("a method failed: nothing was stored")
        np.savez_compressed(FOLDER / "reference.npz", **{k: v.astype(np.float16) for k, v in _maps(tmp / "methods", cards).items()})
