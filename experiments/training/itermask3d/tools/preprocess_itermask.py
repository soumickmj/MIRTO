#!/usr/bin/env python
"""
Preprocess heterogeneous skull-stripped brain MRI into the exact folder layout
that IterMask3D's dataloader.py expects, WITHOUT modifying the repo core.

Output layout (per --out_root):
    out_root/image/<subj>.nii.gz             normalized image, 192^3
    out_root/image_highfreq/<subj>.nii.gz    FFT high-pass of image, 192^3
    out_root/brainmask/<subj>.nii.gz         binary brain mask {0,1}, 192^3
    out_root/label/<subj>.nii.gz             (test only) binary tumour GT {0,1}, 192^3

The model is then run with --train_modality image / --test_modality image.

Per-volume pipeline (kept as close to the paper as the heterogeneous,
already-skull-stripped data allows):
  1. brainmask = fill_holes(|image| > 0)         (image!=0 -> robust to MOOD
                                                   negative in-brain intensities)
  2. resize image -> 192^3 (trilinear), mask/label -> 192^3 (nearest)
  3. intensity normalize to [0,1] inside brain using the 1st/99th percentile
     (robust to outliers; handles raw IXI 0..848 and MOOD -0.5..1.15), then
     zero out background so masked-region reconstruction stays well-defined.
  4. high-frequency channel = paper's FFT high-pass (radius 15), copied verbatim
     from dataloader.py's logic, computed on the normalized image.

The FFT high-pass block is identical to the one already present in
IterMask3D/dataloader.py so the precomputed *_highfreq matches what the model
saw conceptually during the paper's pipeline.
"""

import os
import sys
import glob
import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import nibabel as nib
from scipy.ndimage import zoom, binary_fill_holes

warnings.filterwarnings("ignore")

TARGET = 192


def resize_to(vol, size, order):
    """Resize a 3D volume to (size,size,size) with the given spline order."""
    factors = [size / s for s in vol.shape]
    return zoom(vol, factors, order=order)


def high_freq(img):
    """Paper's FFT high-pass (radius 15), verbatim logic from dataloader.py."""
    y_input = np.fft.fftshift(np.fft.fftn(img))
    center = (img.shape[0] // 2, img.shape[1] // 2, img.shape[2] // 2)
    X, Y, Z = np.ogrid[:img.shape[0], :img.shape[1], :img.shape[2]]
    radius = 15
    dist = np.sqrt((X - center[0]) ** 2 + (Y - center[1]) ** 2 + (Z - center[2]) ** 2)
    mask = dist >= radius
    y_masked = mask * y_input
    abs_masked = np.abs(y_masked)
    angle = np.angle(y_input)
    abs_ones = np.ones(np.abs(y_input).shape)
    abs_mask_zerotot1 = abs_masked * mask + abs_ones * ~mask
    fft_ = abs_mask_zerotot1 * np.exp((1j) * angle)
    out = np.fft.ifftn(np.fft.ifftshift(fft_))
    return np.real(out)


def normalize_brain(img, mask):
    """1-99 percentile min-max into [0,1] inside brain; background forced to 0."""
    brain = img[mask > 0]
    if brain.size == 0:
        return np.zeros_like(img, dtype=np.float32)
    lo = np.percentile(brain, 1)
    hi = np.percentile(brain, 99)
    if hi <= lo:
        hi = brain.max()
        lo = brain.min()
    if hi <= lo:
        hi = lo + 1.0
    norm = (img - lo) / (hi - lo)
    norm = np.clip(norm, 0.0, 1.0)
    norm = norm * (mask > 0)
    return norm.astype(np.float32)


def process_one(args):
    subj, img_path, label_path, out_root = args
    try:
        img_nib = nib.load(img_path)
        img = img_nib.get_fdata().astype(np.float32)

        # brain mask from non-zero (robust to negative in-brain MOOD values)
        mask0 = (img != 0)
        mask0 = binary_fill_holes(mask0)

        img_r = resize_to(img, TARGET, order=1)
        mask_r = resize_to(mask0.astype(np.float32), TARGET, order=0)
        mask_r = (mask_r > 0.5).astype(np.float32)

        norm = normalize_brain(img_r, mask_r)
        hf = high_freq(norm).astype(np.float32)

        affine = np.eye(4, dtype=np.float32)
        nib.save(nib.Nifti1Image(norm, affine),
                 os.path.join(out_root, "image", subj + ".nii.gz"))
        nib.save(nib.Nifti1Image(hf, affine),
                 os.path.join(out_root, "image_highfreq", subj + ".nii.gz"))
        nib.save(nib.Nifti1Image(mask_r.astype(np.float32), affine),
                 os.path.join(out_root, "brainmask", subj + ".nii.gz"))

        if label_path is not None:
            lab = nib.load(label_path).get_fdata().astype(np.float32)
            lab = (lab > 0).astype(np.float32)
            lab_r = resize_to(lab, TARGET, order=0)
            lab_r = (lab_r > 0.5).astype(np.float32)
            nib.save(nib.Nifti1Image(lab_r, affine),
                     os.path.join(out_root, "label", subj + ".nii.gz"))
        return (subj, "ok")
    except Exception as e:  # noqa
        return (subj, f"ERROR {type(e).__name__}: {e}")


def collect_flat(raw_dir):
    """Training style: every *.nii.gz under raw_dir is an image. subj = stem."""
    items = []
    for p in sorted(glob.glob(os.path.join(raw_dir, "*.nii.gz"))):
        subj = os.path.basename(p)[:-len(".nii.gz")]
        items.append((subj, p, None))
    return items


def collect_brats(brats_raw, modality, seg_dir):
    """BraTS style: image = BraTS_raw/<id>/<id>_<mod>.nii.gz,
       label = seg_dir/<id>_<mod>_seg.nii.gz."""
    items = []
    for d in sorted(glob.glob(os.path.join(brats_raw, "*/"))):
        sid = os.path.basename(os.path.normpath(d))
        img = os.path.join(d, f"{sid}_{modality}.nii.gz")
        seg = os.path.join(seg_dir, f"{sid}_{modality}_seg.nii.gz")
        if not os.path.isfile(img):
            continue
        if not os.path.isfile(seg):
            print(f"WARN no seg for {sid} ({seg}) -> skipped", flush=True)
            continue
        items.append((sid, img, seg))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--workers", type=int, default=8)
    # training / flat style
    ap.add_argument("--raw_dir", default=None,
                    help="flat dir of *.nii.gz images (training datasets)")
    # BraTS test style
    ap.add_argument("--brats_raw", default=None)
    ap.add_argument("--brats_modality", default=None, choices=["t1", "t2", "flair"])
    ap.add_argument("--brats_seg_dir", default=None)
    ap.add_argument("--limit", type=int, default=0,
                    help="process only first N (smoke test); 0 = all")
    args = ap.parse_args()

    is_test = args.brats_raw is not None
    for sub in ["image", "image_highfreq", "brainmask"] + (["label"] if is_test else []):
        os.makedirs(os.path.join(args.out_root, sub), exist_ok=True)

    if is_test:
        assert args.brats_modality and args.brats_seg_dir, \
            "BraTS mode needs --brats_modality and --brats_seg_dir"
        items = collect_brats(args.brats_raw, args.brats_modality, args.brats_seg_dir)
    else:
        assert args.raw_dir, "training mode needs --raw_dir"
        items = collect_flat(args.raw_dir)

    if args.limit > 0:
        items = items[:args.limit]

    print(f"to process: {len(items)} volumes -> {args.out_root}", flush=True)
    tasks = [(subj, img, lab, args.out_root) for (subj, img, lab) in items]

    ok, fail = 0, 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one, t) for t in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            subj, status = f.result()
            if status == "ok":
                ok += 1
            else:
                fail += 1
                print(f"  {subj}: {status}", flush=True)
            if i % 100 == 0:
                print(f"  ... {i}/{len(tasks)} done (ok={ok} fail={fail})", flush=True)

    print(f"DONE: ok={ok} fail={fail} total={len(tasks)}", flush=True)
    if fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
