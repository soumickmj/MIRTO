"""Run methods on scans: prepare, one worker process per method, results on the original scan, report."""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from mirto import __version__
from mirto.core.calibration import thresholds
from mirto.core.io import InputError, save, scratch_in
from mirto.core.preprocess import AFFINE, Prepared, back_to_native, in_parallel, prepare, tissue
from mirto.registry import lock, weights_root
from mirto.report import write_report, write_summary

VALIDATION = "24 validation scans of BraTS 2020"
NOTICE = "Research use only."


def pick_device(wanted: str) -> str:
    import torch

    if wanted == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if wanted.startswith("cuda") and not torch.cuda.is_available():
        raise InputError("no GPU can be used. In a container add --nv to the start line, or choose --device cpu")
    return wanted


def new_output(folder: Path) -> Path:
    if folder.exists() and any(p for p in folder.iterdir() if not p.name.startswith(".tmp-")):
        raise InputError(f"{folder} is not empty. Give a new output folder, so that no earlier result is overwritten")
    try:
        folder.mkdir(parents=True, exist_ok=True)
        scratch_in(folder)
    except OSError as e:
        raise InputError(f"cannot write to {folder} ({e.strerror}). In a container bind a folder: --bind $PWD:/work") from e
    return folder


def case_names(paths: list[Path], keep: bool) -> list[str]:
    if not keep:
        return [f"case_{i:03d}" for i in range(1, len(paths) + 1)]
    names = [p.name.removesuffix(".gz").removesuffix(".nii") for p in paths]
    if len(set(names)) < len(names):
        raise InputError("two scans have the same name: leave --keep-names out")
    return names


def _name_cases(paths: list[Path], output: Path, keep_names: bool) -> list[str]:
    names = case_names(paths, keep_names)
    if not keep_names:
        with (output / "case_key.csv").open("w", newline="") as f:
            rows = csv.writer(f)
            rows.writerow(["case", "input (DO NOT SHARE THIS FILE: names and paths may identify a person)"])
            rows.writerows(zip(names, map(str, paths)))
    return names


def prepare_cases(paths: list[Path], output: Path, device: str, preprocessed: bool, keep_names: bool, force: bool) -> dict[str, Prepared]:
    """Preprocessing of every scan, saved in ``output``. Returns the cases that may be analysed."""
    names = _name_cases(paths, output, keep_names)
    return _prepare(names, paths, output, device, preprocessed, keep_names, force)


def prepare_folder(paths: list[Path], output: Path, device: str, preprocessed: bool, keep_names: bool, force: bool, tissue_maps: bool) -> int:
    """Preparation alone, 16 scans at a time, so that hundreds of scans do not have to fit into the main memory. Returns how many are usable."""
    names, usable = _name_cases(paths, output, keep_names), 0
    for i in range(0, len(paths), 16):
        cases = _prepare(names[i : i + 16], paths[i : i + 16], output, device, preprocessed, keep_names, force)
        if tissue_maps:
            make_tissue_maps(cases, output)
        usable += len(cases)
    return usable


def _prepare(names, paths, output, device, preprocessed, keep_names, force) -> dict[str, Prepared]:
    print(f"Preparing {len(paths)} scan(s)" + ("" if preprocessed else ": brain extraction and registration"), flush=True)
    good = {}
    for name, path, p in zip(names, paths, prepare(paths, device, preprocessed)):
        if isinstance(p, Exception):
            print(f"  {name}: NOT USED, {p}")
            text = str(p) if keep_names else str(p).replace(str(path), "the scan")  # a path may name a person
            (output / name).mkdir()
            (output / name / "NOT_ANALYSED.txt").write_text(text + "\n")
            continue
        p.save(output / name / "preprocessing")
        for text in p.warnings:
            print(f"  {name}: note, {text}")
        if p.problems and not force:
            print(f"  {name}: STOPPED, {'; '.join(p.problems)}. Look at {name}/preprocessing; --force runs it anyway")
            (output / name / "NOT_ANALYSED.txt").write_text("\n".join(p.problems) + "\n")
            continue
        good[name] = p
    return good


def make_tissue_maps(cases: dict[str, Prepared], output: Path) -> None:
    print("  Tissue maps (FSL FAST), a few minutes per scan", flush=True)

    def one(item):
        name, p = item
        try:
            tissue(p, output / name / "preprocessing")
        except (RuntimeError, OSError) as e:  # the method that needs the map reports this case as failed, the others go on
            print(f"  {name}: no tissue map, {e}", flush=True)

    in_parallel(one, list(cases.items()))


def run_method(card: dict, cases: dict[str, Prepared], output: Path, device: str) -> dict[str, str]:
    """One worker for all cases. Returns the outcome per case, "ok" or what went wrong."""
    with tempfile.TemporaryDirectory() as tmp:
        job = Path(tmp) / "job.json"
        pairs = []
        for name in cases:
            (output / name / card["id"]).mkdir(exist_ok=True)
            pairs.append((str(output / name / "preprocessing"), str(output / name / card["id"] / "z.npz")))
        job.write_text(json.dumps(dict(card=card, device=device, cases=pairs)))
        done = subprocess.run([sys.executable, "-W", "ignore", "-m", "mirto.inference.worker", str(job)], stderr=subprocess.PIPE, text=True)
        result = job.with_suffix(".done")
        if done.returncode or not result.exists():
            why = "killed, most likely because the main memory is full" if done.returncode in (-9, 137) else done.stderr.strip()
            return {name: f"the method stopped: {why[-1500:]}" for name in cases}
        outcome = json.loads(result.read_text())
    return {name: outcome[out] for name, (_, out) in zip(cases, pairs)}


def weights_hashes(card: dict) -> dict[str, str]:
    """Released weights are looked up in the lock file, weights of the user are read."""
    released = lock().get(card["id"], {}).get("files", {})
    if released and not card.get("own_weights"):
        return {k: v["sha256"] for k, v in released.items()}
    if not (weights_root() / card["id"] / "model.safetensors").exists():  # a rule on the maps of other methods
        return {}
    with (weights_root() / card["id"] / "model.safetensors").open("rb") as f:
        return {"model.safetensors": hashlib.file_digest(f, "sha256").hexdigest()}


def decide(z: np.ndarray, brain: np.ndarray, cut: float, limit: float) -> tuple[list[dict], float]:
    """Anomaly yes or no per axial slice (SRI24, 1 mm voxels), and the marked volume in cm3.

    The volume is anomalous if more than ``limit`` cm3 lie above ``cut``. A slice is anomalous if more of it does than its share of
    ``limit``, in proportion to its brain area. Slices the method did not look at have no answer.
    """
    seen, hit = np.isfinite(z), z > cut  # NaN > cut is False
    areas, marked = seen.sum(axis=(0, 1)), hit.sum(axis=(0, 1))
    rows = []
    for k in np.flatnonzero(brain.any(axis=(0, 1)) | (areas > 0)):
        row = dict(slice=int(k), anomaly="not analysed", highest_value="", area_above_threshold_cm2="", area_limit_cm2="", analysed_area_cm2=0.0)
        if areas[k]:
            share = limit * 1000 * areas[k] / areas.sum()
            row |= dict(anomaly=bool(marked[k] > share), highest_value=round(float(np.nanmax(z[:, :, k])), 2),
                        area_above_threshold_cm2=round(marked[k] / 100, 2), area_limit_cm2=round(share / 100, 2),
                        analysed_area_cm2=round(areas[k] / 100, 2))  # fmt: skip
        rows.append(row)
    return rows, float(marked.sum() / 1000)


def finish(card: dict, p: Prepared, folder: Path, budget: int | None, threshold: float | None, forced: bool, min_volume: float | None = None) -> dict:
    """Map and mask on the original scan, the answer per slice and per volume, and result.json."""
    file = folder / "z.npz"
    with np.load(file) as f:
        z, coverage = f["z"], float(f["coverage"])
    healthy = "the healthy scans used to calibrate these weights" if card.get("own_weights") else VALIDATION
    if "unit" in card:  # a map in a unit of its own has one fixed threshold
        budget = None
    cut = thresholds(Path(card["calibration"]))[card["id"]][str(budget or card.get("cut", 20))] if threshold is None else threshold
    # a method that decides on a mask itself needs no limit: every marked voxel counts
    limit = min_volume if min_volume is not None else 0 if "unit" in card else budget or 20
    slices, volume = decide(z, p.brain, cut, limit)
    with (folder / "slices.csv").open("w", newline="") as f:
        rows = csv.DictWriter(f, slices[0])
        rows.writeheader()
        rows.writerows({k: str(v).lower() if isinstance(v, bool) else v for k, v in row.items()} for row in slices)
    filled = np.nan_to_num(z, nan=0.0)
    save(filled.astype(np.float32), AFFINE, folder / "map_sri24.nii.gz")
    native = back_to_native(filled, p).astype(np.float32)
    mask = native > cut
    save(native, p.native_affine, folder / "map_native.nii.gz")
    save(mask.astype(np.uint8), p.native_affine, folder / "mask_native.nii.gz")
    warnings = list(p.warnings) + [f"FORCED although the scan failed a check: {x}" for x in (p.problems if forced else [])]
    if coverage < 0.98:
        warnings.append(f"{card['name']} looked at {coverage:.0%} of the brain only; the rest of the map is 0")
    result = dict(
        notice=NOTICE, method=card["id"], name=card["name"], version=__version__,
        weights_sha256=weights_hashes(card), unit=card["unit"] if "unit" in card else f"standard deviations from healthy tissue in {healthy}" if card["calibration"] else "plain difference between scan and healthy version, not calibrated",
        threshold=round(cut, 4),
        threshold_origin="given by the user, or the default for uncalibrated weights" if threshold is not None and not card["calibration"] else
        "given by the user" if threshold is not None else
        card["cut_origin"] if not budget and "cut" in card else
        f"mean false-positive volume of {budget or 20} cm3 on {healthy}",
        anomaly=volume > limit, volume_sri24_cm3=round(volume, 2), volume_limit_cm3=limit,
        slices_anomalous=sum(s["anomaly"] is True for s in slices), slices_analysed=sum(s["anomaly"] != "not analysed" for s in slices),
        volume_above_threshold_cm3=round(float(mask.sum() * abs(np.linalg.det(p.native_affine[:3, :3])) / 1000), 2),
        highest_value=round(float(native.max()), 2), brain_analysed=round(coverage, 3),
        warnings=warnings, licence=card["licence"], citation=card["citation"],
    )  # fmt: skip
    (folder / "result.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    return result


def infer(
    paths: list[Path], output: Path, cards: list[dict], device: str = "auto", budget: int | None = None, threshold: float | None = None,
    preprocessed: bool = False, keep_names: bool = False, force: bool = False, further_images=None,
    min_volume: float | None = None,
) -> int:  # fmt: skip
    """Returns the number of things that went wrong (scans not used and methods that failed).

    ``further_images(cases, output)`` may add ``<case>/preprocessing/<name>_sri24.nii.gz`` for cards that need more than the T2.
    """
    output, device = new_output(Path(output)), pick_device(device)
    cases = prepare_cases(paths, output, device, preprocessed, keep_names, force)
    if cases and further_images:
        further_images(cases, output)
    wrong, results = len(paths) - len(cases), {name: [] for name in cases}
    if cases and any("tissue" in card["needs"] for card in cards):
        make_tissue_maps(cases, output)
    for card in cards if cases else []:
        print(f"  {card['name']} on {device}", flush=True)
        for name, outcome in run_method(card, cases, output, device).items():
            folder = output / name / card["id"]
            if outcome != "ok":
                wrong += 1
                (folder / "FAILED.txt").write_text(outcome + "\n")
                results[name].append(dict(method=card["id"], name=card["name"], error=outcome))
                if len(cases) == 1 or outcome.startswith("the method stopped"):
                    print(f"    {name}: {outcome.splitlines()[-1]}")
                continue
            r = finish(card, cases[name], folder, budget, threshold, force, min_volume)
            results[name].append(r)
            print(f"    {name}: anomaly {str(r['anomaly']).lower()}, {r['volume_sri24_cm3']} cm3 above the threshold, "
                  f"{r['slices_anomalous']} of {r['slices_analysed']} slices anomalous")  # fmt: skip
    for file in output.glob("*/*/z.npz"):  # methods that use other methods have read them by now
        file.unlink()
    for name, p in cases.items():
        write_report(output / name, name, p, results[name])
    if cases:
        write_summary(output / "summary.csv", results)
        print(f"Done. Open {output / next(iter(cases)) / 'report.html'}")
    print(NOTICE)
    return wrong


