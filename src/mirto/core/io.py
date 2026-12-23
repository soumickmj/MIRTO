"""Read a scan (NIfTI file or DICOM folder) and write results. No patient name, date or DICOM field is ever copied to an output."""
from __future__ import annotations

import atexit
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np

NIFTI = (".nii", ".nii.gz")


class InputError(ValueError):
    """The scan cannot be used. The message is written for the person who runs the program."""


def is_nifti(path: Path) -> bool:
    return path.name.lower().endswith(NIFTI)


def find_scans(folder: Path) -> list[Path]:
    """Every scan of a folder: its NIfTI files, and each of its subfolders (one DICOM series or one NIfTI file each)."""
    scans = [p for p in sorted(folder.iterdir()) if not p.name.startswith(".") and (p.is_dir() or is_nifti(p))]
    if not scans:
        raise InputError(f"{folder} holds no NIfTI file and no subfolder")
    return scans


def load_scan(path: str | Path) -> nib.Nifti1Image:
    """One 3-D volume, from a NIfTI file, a folder with exactly one NIfTI file, or a folder with one DICOM series."""
    path = Path(path)
    if not path.exists():
        raise InputError(
            f"{path} does not exist. Inside a container only bound folders can be seen: add --bind /your/folder:/data "
            "to the start line and use the path below /data"
        )
    if path.is_dir():
        inside = [p for p in path.iterdir() if is_nifti(p)]
        if len(inside) > 1:
            raise InputError(f"{path} holds {len(inside)} NIfTI files: give the T2 file itself")
        return load_scan(inside[0]) if inside else _from_dicom(path)
    if not is_nifti(path):
        raise InputError(f"{path.name} is not NIfTI (.nii or .nii.gz); for DICOM give the folder of the series, not one file")
    try:
        image = nib.load(path)
        data = np.asarray(image.dataobj, dtype=np.float32)
    except Exception as e:
        raise InputError(f"{path.name} cannot be read as NIfTI: {e}") from e
    return _checked(nib.Nifti1Image(data, image.affine), path.name)


def _from_dicom(folder: Path) -> nib.Nifti1Image:
    with tempfile.TemporaryDirectory() as tmp:
        try:
            done = subprocess.run(
                ["dcm2niix", "-z", "n", "-b", "n", "-f", "series_%s", "-o", tmp, str(folder)], capture_output=True, text=True
            )
        except FileNotFoundError as e:
            raise InputError("dcm2niix is not installed: convert the DICOM series to NIfTI first") from e
        files = sorted(Path(tmp).glob("*.nii"))
        if not files:
            raise InputError(f"no image series found in {folder}: {done.stdout.strip().splitlines()[-1:] or 'not DICOM'}")
        if len(files) > 1:
            raise InputError(f"{folder} holds {len(files)} image series: give a folder with the T2 series only")
        return load_scan(files[0])


def _checked(image: nib.Nifti1Image, name: str) -> nib.Nifti1Image:
    data = np.asarray(image.dataobj)
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise InputError(f"{name} has shape {data.shape}: one 3-D volume is needed")
    if abs(np.linalg.det(image.affine[:3, :3])) < 1e-6 or not np.isfinite(image.affine).all():
        raise InputError(f"{name} has no usable orientation in its header")
    if not np.isfinite(data).all():
        data = np.nan_to_num(data, nan=0, posinf=0, neginf=0)
    if data.max() <= data.min():
        raise InputError(f"{name} is empty: every voxel has the same value")
    if np.mean(data < -500) > 0.05:
        raise InputError(f"{name} looks like CT (values far below zero). These methods need a T2-weighted MRI scan")
    extent = nib.affines.voxel_sizes(image.affine) * data.shape
    if min(data.shape) < 10 or extent.min() < 80:
        raise InputError(f"{name} covers {' x '.join(f'{e:.0f}' for e in extent)} mm: a scan of the whole head is needed")
    return nib.Nifti1Image(data, image.affine)


def scratch_in(folder: Path) -> None:
    """Keep temporary files in ``folder`` until the program ends. In a container /tmp may hold 64 MB only (apptainer --containall)."""
    scratch = tempfile.mkdtemp(prefix=".tmp-", dir=folder)
    atexit.register(shutil.rmtree, scratch, ignore_errors=True)
    tempfile.tempdir = os.environ["TMPDIR"] = scratch  # for this process and for the programs it starts


def save(data: np.ndarray, affine: np.ndarray, path: Path) -> None:
    """NIfTI with an empty header apart from the geometry."""
    image = nib.Nifti1Image(data, affine)
    image.header.set_xyzt_units("mm")
    nib.save(image, path)
