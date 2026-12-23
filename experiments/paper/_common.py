"""Shared code of the analysis scripts: command line, data layout, normalisation, post-processing,
threshold rules and bootstrap summaries. See README.md for the data layout."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment

from mirto.evaluation import evaluator as ev
from mirto.evaluation import multiverse as mv

SEED = 20260922
TAUS = np.round(np.arange(0.0, 1.0001, 0.005), 4)
FIXED_IDX = int(np.argmin(np.abs(TAUS - 0.5)))
BUDGETS = [5, 10, 20, 40]
SUPPORTS = ["full", "fov"]
ARMS = ["global", "hyst", "hyst+p1"]
LDEFS = ["6conn_floor", "26conn_floor", "6conn_nofloor"]
CRITS = ["iou10", "iou25", "iou50", "any"]
AGGS = ["mean", "median", "pooled"]
PROTOCOLS = ["val24", "conformal", "testmatched", "fixed", "oracle"]
METRICS = ["dice", "auroc_vox", "auprc_vox", "lesion_sens", "slice_auroc_marg", "slice_auroc_adj"]
ALPHA, SENS_GUARD, NBIN = 0.10, 0.03, 4096
FLOOR_VOX, SEED_MARGIN, SMALL_MM3 = 50, 0.15, 17414.67
S6, S26 = ndi.generate_binary_structure(3, 1), ndi.generate_binary_structure(3, 3)
LESION_DEFS = [("6conn_floor", S6, FLOOR_VOX), ("26conn_floor", S26, FLOOR_VOX), ("6conn_nofloor", S6, 0)]
BASELINES = ["t2", "flair"]


# ---------------------------------------------------------------- command line and data
def parser(description, data=False, scores=False):
    """Argument parser with --results and, optionally, --data and the method options."""
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    if data:
        p.add_argument("--data", default=os.environ.get("MIRTO_DATA"), help="data folder (or MIRTO_DATA)")
        p.add_argument("--maps", default="maps", help="sub-folder of each subject that holds the maps")
        p.add_argument("--voxel-mm3", type=float, default=1.0, help="voxel volume of the common grid")
    p.add_argument("--results", default=os.environ.get("MIRTO_RESULTS"), help="results folder (or MIRTO_RESULTS)")
    p.add_argument("--exclude", nargs="*", default=[], help="subject folder names to leave out")
    if data or scores:
        p.add_argument("--methods", nargs="+", default=None, help="learnt methods (default: all found)")
    if scores:
        p.add_argument("--scores", default=None, help="folder of score arrays (default: <results>/scores)")
    return p


def parse(p, argv=None):
    args = p.parse_args(argv)
    for name in ("data", "results"):
        if hasattr(args, name):
            if getattr(args, name) is None:
                p.error(f"--{name} or MIRTO_{name.upper()} is required")
            setattr(args, name, Path(getattr(args, name)))
    args.results.mkdir(parents=True, exist_ok=True)
    if hasattr(args, "scores"):
        args.scores = Path(args.scores) if args.scores else args.results / "scores"
    return args


def subjects(args, split):
    root = args.data / split
    found = sorted(d.name for d in root.iterdir() if d.is_dir() and d.name not in set(args.exclude))
    if not found:
        raise SystemExit(f"no subject folders in the {split} split")
    return found


def map_methods(args, split="test"):
    if args.methods:
        return list(args.methods)
    first = args.data / split / subjects(args, split)[0] / args.maps
    return sorted(f.name.split(".nii")[0] for f in first.glob("*.nii*"))


def volume(path):
    """NIfTI array on the common grid, returned in (z, x, y) order."""
    import nibabel as nib

    return np.ascontiguousarray(np.asanyarray(nib.load(path).dataobj).transpose(2, 0, 1))


def subject_dir(args, split, sid):
    return args.data / split / sid


def load_masks(args, split, sid):
    d = subject_dir(args, split, sid)
    return volume(d / "ref.nii.gz") > 0, volume(d / "brain.nii.gz") > 0


def optional(args, split, sid, *parts):
    path = subject_dir(args, split, sid).joinpath(*parts)
    return volume(path) if path.exists() else None


def load_map(args, split, sid, method, shape):
    """Map and field of view of a method (or of the baselines ``t2`` and ``flair``)."""
    d = subject_dir(args, split, sid)
    if method in BASELINES:
        return volume(d / f"{method}.nii.gz").astype(np.float32), np.ones(shape, bool)
    a = np.nan_to_num(volume(d / args.maps / f"{method}.nii.gz").astype(np.float32))
    fov = optional(args, split, sid, "fov", f"{method}.nii.gz")
    fov = np.ones(shape, bool) if fov is None else fov > 0
    return np.where(fov, a, 0).astype(np.float32), fov


def normalise(a, support):
    """Per-subject min-max inside the evaluation support."""
    lo, hi = float(a[support].min()), float(a[support].max())
    return ((a - lo) / (hi - lo + 1e-8)).astype(np.float32)


# ---------------------------------------------------------------- post-processing and matching
def hysteresis(m, seed, grow):
    """Components (26-connectivity) of ``m >= grow`` that contain a voxel ``>= seed``."""
    lab, n = ndi.label(m >= grow, structure=S26)
    keep = np.zeros(n + 1, bool)
    keep[np.unique(lab[m >= seed])] = True
    keep[0] = False
    return keep[lab]


def most_persistent_branch(m, brain, levels=32, min_voxels=FLOOR_VOX):
    """Support of the most persistent max-tree branch of at least ``min_voxels``.

    Superlevel components are followed over ``levels`` values from the maximum down to the median
    inside the brain; a branch is born at its regional maximum, ends where it joins a stronger one,
    and is cut half way between the two levels.
    """
    v = m * brain
    lo, hi = float(np.quantile(v[brain], 0.50)), float(v.max())
    empty = np.zeros(m.shape, bool)
    if hi <= lo:
        return empty
    grid = np.linspace(hi, lo, levels)
    birth, merge, previous = {}, {}, None
    for t in grid:
        lab, n = ndi.label(v >= np.float32(t), structure=S26)
        if n == 0:
            continue
        owner = set()
        for pos in ndi.maximum_position(v, lab, index=np.arange(1, n + 1)):
            key = int(np.ravel_multi_index(pos, v.shape))
            owner.add(key)
            birth.setdefault(key, float(t))
            merge.setdefault(key, lo)
        for key in (previous or set()) - owner:
            if merge[key] == lo:
                merge[key] = float(t)
        previous = owner
    ranked = sorted((k for k in birth if birth[k] > merge[k]), key=lambda k: merge[k] - birth[k])
    cache = {}
    for key in ranked:
        level = int(np.argmin(np.abs(grid - (birth[key] - 0.5 * (birth[key] - merge[key])))))
        if level not in cache:
            cache[level] = ndi.label(v >= np.float32(grid[level]), structure=S26)[0]
        cid = cache[level][np.unravel_index(key, v.shape)]
        if cid:
            support = cache[level] == cid
            if support.sum() >= min_voxels:
                return support
    return empty


def predict(m, support, arm, tau, branch=None):
    """Binary prediction of one post-processing arm at threshold ``tau``."""
    if arm == "global":
        return (m >= tau) & support
    grown = hysteresis(m, max(float(tau), min(0.999, float(tau) + SEED_MARGIN)), float(tau)) & support
    if arm == "hyst" or branch is None or not branch.any():
        return grown
    lab, n = ndi.label(grown)
    if n == 0:
        return grown
    ids = np.unique(lab[branch & (lab > 0)])
    return np.isin(lab, ids[ids > 0])


def match_iou(ref_lab, keep, ref_sizes, pred_lab, n_pred):
    """One-to-one maximum-IoU matching of the reference lesions ``keep``.

    Returns ``(lesion_row, component_id, iou)`` arrays and the number of lesions with any overlap.
    """
    none = (np.zeros(0, int), np.zeros(0, int), np.zeros(0))
    if keep.size == 0 or n_pred == 0:
        return (*none, 0)
    idx = pred_lab > 0
    inter = np.zeros((int(ref_lab.max()) + 1, n_pred + 1), np.int64)
    np.add.at(inter, (ref_lab[idx], pred_lab[idx]), 1)
    pred_sizes = inter.sum(0)
    overlap = inter[keep][:, 1:].astype(float)
    union = ref_sizes[keep][:, None] + pred_sizes[None, 1:] - overlap
    iou = np.where(union > 0, overlap / np.maximum(union, 1.0), 0.0)
    r, c = linear_sum_assignment(-iou)
    return r, c + 1, iou[r, c], int((overlap.sum(1) > 0).sum())


def lesion_labels(ref, structure=S6, floor=FLOOR_VOX):
    """Labelled reference, ids of the lesions of at least ``floor`` voxels, and all sizes."""
    lab, n = ndi.label(ref, structure=structure)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    keep = np.arange(1, n + 1)
    return lab, keep[sizes[keep] >= floor], sizes


# ---------------------------------------------------------------- threshold rules
def fp_cm3(pred, tp, vox_mm3):
    return (pred - tp).astype(float) * vox_mm3 / 1000.0


def dice_curve(tp, pred, gt):
    den = pred + gt[:, None]
    return np.where(den > 0, 2.0 * tp / np.maximum(den, 1), np.nan)


def select_val(tp, pred, gt, hits, n_lesions, vox_mm3, budget):
    """Validation rule: best mean Dice with mean false-positive volume <= budget and lesion
    sensitivity within 3 points of the best feasible one; ties go to the larger threshold."""
    fp = fp_cm3(pred, tp, vox_mm3).mean(0)
    with np.errstate(all="ignore"):
        score = np.nan_to_num(np.nanmean(dice_curve(tp, pred, gt), 0), nan=-np.inf)
    sens = hits.sum(0) / max(float(n_lesions.sum()), 1.0)
    feasible = fp <= budget
    if not feasible.any():
        return None
    candidate = feasible & (sens >= sens[feasible].max() - SENS_GUARD)
    score = np.where(candidate, score, -np.inf)
    return int(np.flatnonzero(score == score.max()).max())


def select_conformal(tp, pred, vox_mm3, budget, alpha=ALPHA):
    """Conformal risk control of the loss 1[FP > budget] on the calibration subjects."""
    loss = (fp_cm3(pred, tp, vox_mm3) > budget).astype(float)
    n = loss.shape[0]
    ok = n / (n + 1.0) * loss.mean(0) + 1.0 / (n + 1.0) <= alpha
    if not ok[-1]:
        return None
    return int(np.flatnonzero(np.logical_and.accumulate(ok[::-1])[::-1]).min())


def select_matched(tp, pred, vox_mm3, budget):
    """Smallest threshold whose mean false-positive volume on these subjects is within budget."""
    ok = np.flatnonzero(fp_cm3(pred, tp, vox_mm3).mean(0) <= budget)
    return int(ok.min()) if ok.size else None


def select_oracle(tp, pred, gt, vox_mm3, budget=np.inf):
    """Per-subject best Dice under the budget; ties go to the larger threshold."""
    score = np.nan_to_num(dice_curve(tp, pred, gt), nan=-np.inf)
    score = np.where(fp_cm3(pred, tp, vox_mm3) <= budget, score, -np.inf)
    return score.shape[1] - 1 - np.argmax(score[:, ::-1], axis=1)


def take(a, t):
    """``a[..., n, T]`` at threshold index ``t`` (a scalar, or one per subject)."""
    if np.ndim(t) == 0:
        return a[..., t]
    return np.take_along_axis(a, np.broadcast_to(t, a.shape[:-1])[..., None], -1)[..., 0]


def interpolated_counts(tp, pred, vox_mm3, budget):
    """Per-subject TP and predicted counts interpolated so the mean FP volume equals the budget."""
    fp = fp_cm3(pred, tp, vox_mm3).mean(0)
    k = select_matched(tp, pred, vox_mm3, budget)
    if k is None:
        return None
    if k == 0 or fp[k - 1] == fp[k]:
        return tp[:, k].astype(float), pred[:, k].astype(float)
    lam = (fp[k - 1] - budget) / (fp[k - 1] - fp[k])
    return tuple(a[:, k - 1] + lam * (a[:, k] - a[:, k - 1]) for a in (tp.astype(float), pred.astype(float)))


# ---------------------------------------------------------------- score arrays and summaries
def load_scores(folder, split, method, exclude=()):
    """Score arrays of one method as written by score_maps.py."""
    z = dict(np.load(Path(folder) / f"{split}__{method}.npz", allow_pickle=False))
    if exclude:
        keep = np.flatnonzero(~np.isin(z["subjects"], list(exclude)))
        for key in ("tp", "nles", "hits", "gt", "au", "ap", "slm", "sla"):
            axis = {"tp": 3, "nles": 2, "hits": 5, "gt": 2, "au": 2, "ap": 2, "slm": 2, "sla": 2}[key]
            z[key] = np.take(z[key], keep, axis=axis)
        for key in ("hp", "hn"):
            z[key] = z[key][:, :, keep]
        z["pv"] = z["pv"][:, :, keep]
        new = np.full(len(z["subjects"]), -1)
        new[keep] = np.arange(len(keep))
        rows = new[z["sl_subject"]] >= 0
        for key in [k for k in z if k.startswith("sl_")]:
            z[key] = z[key][..., rows]
        z["sl_subject"] = new[z["sl_subject"]]
        z["subjects"] = z["subjects"][keep]
    return z


def score_methods(args, baselines=False):
    """Methods with test score arrays; baselines are listed last if asked for."""
    found = sorted(f.stem.split("__", 1)[1] for f in args.scores.glob("test__*.npz"))
    if not found:
        raise SystemExit("no score arrays; run score_maps.py first")
    models = list(args.methods) if args.methods else [m for m in found if m not in BASELINES]
    return models + [b for b in BASELINES if baselines and b in found]


def boot_summary(values, idx, how="mean"):
    """Point estimate and percentile interval of a per-subject quantity."""
    x = np.asarray(values, float)
    f = np.nanmean if how == "mean" else np.nanmedian
    lo, hi = mv.percentile_interval(f(x[idx], axis=1))
    return dict(estimate=float(f(x)), lo=lo, hi=hi)


def write(rows, path):
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"wrote {path.name} ({len(rows)} rows)")



# names the scripts import from here
__all__ = ["ev", "mv", "np", "pd", "ndi"]
