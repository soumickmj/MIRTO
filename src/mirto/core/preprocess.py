"""From a scan as the scanner made it to the grid the methods need, and back.

1. HD-BET finds the brain on the original T2.
2. FLIRT registers the skull-stripped T2 to the SRI24 atlas (12 degrees of freedom, correlation ratio). The search is limited to
   30 degrees: with the free search some scans end up turned by 90 degrees.
3. Checks. A scan that fails one is not analysed unless the user insists.
4. Maps are brought back to the original scan with the inverse of the same transform.
"""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform, binary_erosion, binary_fill_holes

from .geometry import SHAPE, crop_to_brain
from .io import InputError, load_scan, save

ATLAS = Path(__file__).resolve().parents[1] / "data" / "atlas"
AFFINE = np.array([[-1, 0, 0, 0], [0, -1, 0, 239], [0, 0, 1, 0], [0, 0, 0, 1.0]])  # SRI24 in the array order of BraTS (LPS)
VOLUME_CM3 = (800, 2200)
MIN_OVERLAP = 0.85  # Dice of the registered brain with the brain of the atlas
THICK_MM = 3.0


@dataclass
class Prepared:
    """One scan on the common grid. ``to_native`` maps voxels of the common grid to voxels of the original scan."""

    t2: np.ndarray
    brain: np.ndarray
    native_shape: tuple[int, int, int]
    native_affine: np.ndarray
    to_native: np.ndarray
    qc: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def z(self) -> tuple[int, int]:
        return crop_to_brain(self.brain)

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        save(self.t2.astype(np.float32), AFFINE, folder / "t2_sri24.nii.gz")
        save(self.brain.astype(np.uint8), AFFINE, folder / "brain_sri24.nii.gz")
        record = dict(
            native_shape=list(self.native_shape), native_affine=self.native_affine.tolist(), to_native=self.to_native.tolist(),
            qc=self.qc, warnings=self.warnings, problems=self.problems,
        )  # fmt: skip
        (folder / "preprocessing.json").write_text(json.dumps(record, indent=1) + "\n")

    @classmethod
    def load(cls, folder: Path) -> Prepared:
        r = json.loads((folder / "preprocessing.json").read_text())
        return cls(
            np.asarray(nib.load(folder / "t2_sri24.nii.gz").dataobj, np.float64),
            np.asarray(nib.load(folder / "brain_sri24.nii.gz").dataobj) > 0,
            tuple(r["native_shape"]), np.array(r["native_affine"]), np.array(r["to_native"]),
            r["qc"], r["warnings"], r["problems"],
        )  # fmt: skip


def fsl(program: str, *args) -> None:
    """Run one FSL program."""
    root = os.environ.get("FSLDIR")
    exe = Path(root) / "bin" / program if root else shutil.which(program)
    if not exe or not Path(exe).exists():
        raise InputError(f"FSL is not installed ({program} not found). Set FSLDIR, use the container, or give prepared scans")
    env = dict(os.environ, FSLOUTPUTTYPE="NIFTI_GZ", FSLDIR=root or str(Path(exe).parents[1]))
    done = subprocess.run([str(exe), *map(str, args)], env=env, capture_output=True, text=True)
    if done.returncode or "ERROR" in done.stderr.upper():
        full = shutil.disk_usage(tempfile.gettempdir()).free < 5e7
        raise RuntimeError(f"{program} failed: {(done.stderr or done.stdout).strip()[-500:]}" + (". The disk is full" if full else ""))


def oriented(image: nib.Nifti1Image, axes: str) -> nib.Nifti1Image:
    """The same image with its array axes turned to the given anatomical order. Nothing is resampled."""
    turn = nib.orientations.ornt_transform(nib.io_orientation(image.affine), nib.orientations.axcodes2ornt(axes))
    return image.as_reoriented(turn)


def _download(url: str, path: str) -> str:
    import requests

    with requests.get(url, stream=True, timeout=100) as answer, open(path, "wb") as file:
        answer.raise_for_status()
        for part in answer.iter_content(1 << 20):
            file.write(part)
    return path


def brain_masks(images: list[nib.Nifti1Image], device: str) -> list[np.ndarray]:
    """HD-BET brain mask of every image, on the grid of that image. The network is loaded once."""
    import torch

    folder = os.environ.get("MIRTO_HDBET")
    with contextlib.redirect_stdout(None):
        from HD_BET import hd_bet_prediction as bet

        if folder:
            bet.folder_with_parameter_files = folder
        else:
            from HD_BET import checkpoint_download

            checkpoint_download.download_file = _download  # its own stops when the server does not name the file size
            checkpoint_download.maybe_download_parameters()
        predictor = bet.get_hdbet_predictor(use_tta=device != "cpu", device=torch.device(device))
    masks = []
    with contextlib.redirect_stdout(None):
        for image in images:
            upright = oriented(image, "RAS")  # HD-BET was trained on this array order
            spacing = nib.affines.voxel_sizes(upright.affine)[::-1]
            array = np.asarray(upright.dataobj, np.float32).transpose(2, 1, 0)[None]
            mask = predictor.predict_single_npy_array(array, dict(spacing=[float(s) for s in spacing]), None, None, False)
            back = oriented(nib.Nifti1Image(mask.transpose(2, 1, 0).astype(np.uint8), upright.affine),
                            "".join(nib.aff2axcodes(image.affine)))  # fmt: skip
            masks.append(binary_fill_holes(np.asarray(back.dataobj) > 0))
    del predictor
    if device != "cpu":
        torch.cuda.empty_cache()
    return masks


def _fsl_voxels(affine: np.ndarray, shape) -> np.ndarray:
    """Voxel index to the millimetre coordinates FLIRT works in: x is mirrored when the determinant is positive."""
    m = np.diag([*nib.affines.voxel_sizes(affine), 1.0])
    if np.linalg.det(affine[:3, :3]) > 0:
        m = m @ np.array([[-1, 0, 0, shape[0] - 1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
    return m


def register(t2: nib.Nifti1Image, brain: np.ndarray) -> Prepared:
    """Skull-stripped T2 to SRI24."""
    turned = oriented(nib.Nifti1Image(np.where(brain, np.maximum(np.asarray(t2.dataobj), 0), 0), t2.affine), "LPS")
    turned_brain = oriented(nib.Nifti1Image(brain.astype(np.float32), t2.affine), "LPS")
    atlas = ATLAS / "sri24_t2.nii.gz"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        save(np.asarray(turned.dataobj, np.float32), turned.affine, tmp / "t2.nii.gz")
        save(np.asarray(turned_brain.dataobj, np.float32), turned.affine, tmp / "brain.nii.gz")
        search = [a for axis in "xyz" for a in (f"-searchr{axis}", "-30", "30")]
        fsl("flirt", "-in", tmp / "t2.nii.gz", "-ref", atlas, "-dof", 12, "-cost", "corratio", *search,
            "-omat", tmp / "m.mat", "-out", tmp / "t2_out.nii.gz")  # fmt: skip
        fsl("flirt", "-in", tmp / "brain.nii.gz", "-ref", atlas, "-applyxfm", "-init", tmp / "m.mat",
            "-interp", "nearestneighbour", "-out", tmp / "brain_out.nii.gz")  # fmt: skip
        flirt = np.loadtxt(tmp / "m.mat")
        out = np.asarray(nib.load(tmp / "t2_out.nii.gz").dataobj, np.float64)
        out_brain = np.asarray(nib.load(tmp / "brain_out.nii.gz").dataobj) > 0.5
    # voxel of the atlas -> millimetres of FLIRT -> voxel of the turned scan -> voxel of the original scan
    to_turned = np.linalg.inv(_fsl_voxels(turned.affine, turned.shape)) @ np.linalg.inv(flirt) @ _fsl_voxels(AFFINE, SHAPE)
    to_native = np.linalg.inv(t2.affine) @ turned.affine @ to_turned
    out = np.where(out_brain, np.maximum(out, 0), 0)
    p = Prepared(out, out_brain & (out > 0), t2.shape, t2.affine, to_native)
    p.qc["scale"] = round(float(abs(np.linalg.det(flirt[:3, :3]))), 3)
    p.qc["brain_cm3"] = round(float(brain.sum() * abs(np.linalg.det(t2.affine[:3, :3])) / 1000), 1)
    p.qc["slice_mm"] = round(float(nib.affines.voxel_sizes(t2.affine).max()), 2)
    return p


def already_prepared(image: nib.Nifti1Image) -> Prepared:
    """A scan that is skull-stripped and in SRI24 space already (BraTS format)."""
    turned = oriented(image, "LPS")
    if turned.shape != SHAPE or not np.allclose(nib.affines.voxel_sizes(turned.affine), 1, atol=0.01):
        raise InputError(
            f"a prepared scan has 240 x 240 x 155 voxels of 1 mm; this one has {' x '.join(map(str, image.shape))}. "
            "For a scan as it comes from the scanner leave --preprocessed out"
        )
    t2 = np.maximum(np.asarray(turned.dataobj, np.float64), 0)
    if (t2 > 0).mean() > 0.5:
        raise InputError("more than half of the volume is not zero: the skull has not been removed. Leave --preprocessed out")
    p = Prepared(t2, t2 > 0, image.shape, image.affine, np.linalg.inv(image.affine) @ turned.affine)
    p.qc["brain_cm3"] = round(float((t2 > 0).sum() / 1000), 1)
    return p


def check(p: Prepared, given_as_prepared: bool = False) -> Prepared:
    """Fill ``problems`` (the scan should not be analysed) and ``warnings``."""
    tissues = np.asarray(nib.load(ATLAS / "sri24_tissues.nii.gz").dataobj)
    head = tissues > 0

    def overlap(brain):
        return float(2 * (brain & head).sum() / max(brain.sum() + head.sum(), 1))

    if not VOLUME_CM3[0] <= p.qc["brain_cm3"] <= VOLUME_CM3[1]:
        p.problems.append(f"brain volume {p.qc['brain_cm3']:.0f} cm3 is outside {VOLUME_CM3[0]} to {VOLUME_CM3[1]} cm3")
    p.qc["atlas_overlap"] = round(overlap(p.brain), 3)
    if p.qc["atlas_overlap"] < MIN_OVERLAP:
        p.problems.append(f"the brain overlaps the atlas by {p.qc['atlas_overlap']:.2f} only (Dice, at least {MIN_OVERLAP})")
    if max(overlap(np.flip(p.brain, axis)) for axis in (1, 2, (1, 2))) > p.qc["atlas_overlap"]:
        p.problems.append("the brain fits the atlas better when it is turned over: the orientation of the scan is wrong")
    if not 0.4 <= p.qc.get("scale", 1) <= 2.0:
        p.problems.append(f"the registration changed the volume by a factor of {p.qc['scale']}")
    if p.qc.get("slice_mm", 0) > THICK_MM:
        p.warnings.append(f"slices of {p.qc['slice_mm']:.1f} mm: {THICK_MM:.0f} mm or thinner is recommended")
    fluid, white = (np.median(p.t2[binary_erosion(tissues == k) & p.brain]) for k in (1, 3))
    p.qc["fluid_to_white_matter"] = round(float(fluid / max(white, 1e-9)), 2)
    if p.qc["fluid_to_white_matter"] < 1:
        p.warnings.append("fluid is darker than white matter, which is unusual for T2: check that this is a T2-weighted scan")
    if not given_as_prepared:
        p.warnings.append("brain extraction and registration are automatic: look at the overlay before using the result")
    return p


def in_parallel(function, jobs: list) -> list:
    """FLIRT and FAST use one core per scan, so several scans run at a time."""
    with ThreadPoolExecutor(max(1, min(len(jobs), len(os.sched_getaffinity(0)), 8))) as pool:
        return list(pool.map(function, jobs))


def prepare(paths: list[Path], device: str, preprocessed: bool = False) -> list[Prepared | Exception]:
    """Prepare scans. One that cannot be used gives its exception instead, so the others still run."""
    images = []
    for path in paths:
        try:
            images.append(load_scan(path))
        except InputError as e:
            images.append(e)
    good = [i for i in images if not isinstance(i, Exception)]
    masks = iter([] if preprocessed or not good else brain_masks(good, device))
    jobs = [(i, None if preprocessed or isinstance(i, Exception) else next(masks)) for i in images]

    def one(job):
        image, mask = job
        if isinstance(image, Exception):
            return image
        try:
            if mask is not None and not mask.any():
                raise InputError("no brain was found")
            return check(already_prepared(image) if preprocessed else register(image, mask), preprocessed)
        except (InputError, RuntimeError, ValueError) as e:
            return e

    return in_parallel(one, jobs)


def tissue(p: Prepared, folder: Path) -> np.ndarray:
    """FSL FAST tissue labels (1 to 3, background 0) of the prepared T2, kept in ``folder``."""
    file = folder / "tissue_sri24.nii.gz"
    if not file.exists():
        with tempfile.TemporaryDirectory() as tmp:
            z0, z1 = p.z
            shift = AFFINE.copy()
            shift[:3, 3] = (AFFINE @ [0, 0, z0, 1])[:3]
            save(p.t2[:, :, z0:z1].astype(np.float32), shift, Path(tmp) / "t2.nii.gz")
            fsl("fast", "-t", 2, "-n", 3, "-g", "-b", "-B", "-o", Path(tmp) / "t2", Path(tmp) / "t2.nii.gz")
            labels = np.zeros(SHAPE, np.uint8)
            labels[:, :, z0:z1] = np.asarray(nib.load(Path(tmp) / "t2_seg.nii.gz").dataobj)
        save(labels, AFFINE, file)
    return np.asarray(nib.load(file).dataobj)


def back_to_native(volume: np.ndarray, p: Prepared, order: int = 1) -> np.ndarray:
    """A volume of the common grid on the voxels of the original scan."""
    from_native = np.linalg.inv(p.to_native)
    return affine_transform(volume.astype(np.float32), from_native[:3, :3], from_native[:3, 3], p.native_shape, order=order)
