"""
AnomalyDINO for healthy-brain-MRI -> tumour anomaly detection (NIfTI-native).

Training-free pipeline (matches the paper's design):

  1. build_membank : extract DINOv2 patch features from healthy reference
                     slices (IXI/MOOD) and store them in a FAISS L2 index.
                     This is the reusable "trained" artifact.

  2. infer         : for every BraTS subject/slice, extract DINOv2 features,
                     compute the 1-NN distance to the memory bank, build a
                     256x256 anomaly heatmap (paper post-processing: brain-voxel
                     zeroing), and save per-subject:
                       <subj>.npz        (anomaly_maps, gt_masks, slice_ids)  <- for eval
                       <subj>_heatmap.nii.gz   (continuous, 256x256xD)
                       <subj>_mask.nii.gz      (binary {0,1}, 256x256xD)

No metrics are computed here (done post-hoc by a separate evaluation script).

The DINOv2 backbone, FAISS search, mean_top1p and dists2map are reused
unchanged from the original repository.
"""

import os
import time
import json
import argparse

import numpy as np
import nibabel as nib
import faiss
import torch
from safetensors.torch import load_file, save_file

from src.backbones import get_model
from src.utils import dists2map
from src.nifti_data import (
    load_volume,
    list_volume_paths,
    slice_to_rgb,
    brain_mask_from_slice,
    resize_mask,
    axial_slice_indices,
)

try:
    import wandb
    _HAS_WANDB = True
except Exception:
    _HAS_WANDB = False


# --------------------------------------------------------------------------- #
# args
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["build_membank", "infer"])

    # shared
    p.add_argument("--model_name", default="dinov2_vits14")
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--knn_metric", default="L2_normalized",
                   choices=["L2", "L2_normalized"])
    p.add_argument("--k_neighbors", type=int, default=1)
    p.add_argument("--membank_path", required=True,
                   help="Path to the FAISS index file (.faiss).")
    p.add_argument("--wandb_project", default="AnomalyDINO")
    p.add_argument("--wandb_run_name", default=None)
    p.add_argument("--no_wandb", action="store_true")

    # build_membank
    p.add_argument("--train_raw", help="Directory with healthy *.nii.gz volumes.")
    p.add_argument("--extend", help="Memory bank (.safetensors) to which the patches are added.")
    p.add_argument("--n_ref_volumes", type=int, default=50)
    p.add_argument("--slice_stride", type=int, default=2)
    p.add_argument("--central_fraction", type=float, default=0.8)
    p.add_argument("--min_brain_frac", type=float, default=0.02,
                   help="Skip slices whose brain area fraction is below this.")
    p.add_argument("--seed", type=int, default=0)

    # infer
    p.add_argument("--brats_raw", help="BraTS_raw directory (per-subject folders).")
    p.add_argument("--seg_dir", help="Binary GT dir (BraTS_T1_seg or BraTS_T2_seg).")
    p.add_argument("--modality", default="t2", choices=["t1", "t2", "flair", "t1ce"])
    p.add_argument("--out_dir", help="Output directory for predictions.")
    p.add_argument("--bin_percentile", type=float, default=98.0,
                   help="Per-volume percentile (over brain voxels) for the "
                        "binary mask threshold.")
    p.add_argument("--search_backend", default="torch_gpu",
                   choices=["faiss", "torch_gpu"],
                   help="kNN search backend. 'torch_gpu' batches DINOv2 forward "
                        "passes and runs cosine 1-NN on the GPU (fast, identical "
                        "result to the FAISS L2_normalized path). 'faiss' keeps "
                        "the original per-slice CPU FAISS search.")
    p.add_argument("--batch_slices", type=int, default=16,
                   help="Number of slices per DINOv2 forward pass (torch_gpu).")
    p.add_argument("--membank_chunk", type=int, default=100000,
                   help="Memory-bank chunk size for the GPU matmul (torch_gpu).")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def init_wandb(args, mode_tag, extra):
    if args.no_wandb or not _HAS_WANDB:
        return None
    try:
        run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name or f"{mode_tag}_{int(time.time())}",
            config={**vars(args), **extra, "mode_tag": mode_tag},
        )
        return run
    except Exception as e:
        print(f"[wandb] disabled ({e})")
        return None


def slice_distance_map(model, rgb, knn_index, knn_metric, k):
    """Return the patch-grid distance map (grid_h, grid_w) for one RGB slice."""
    img_tensor, grid_size = model.prepare_image(rgb)
    features = model.extract_features(img_tensor).astype("float32")
    if knn_metric == "L2_normalized":
        faiss.normalize_L2(features)
        distances, _ = knn_index.search(features, k=k)
        if k > 1:
            distances = distances.mean(axis=1)
        distances = distances / 2.0  # = cosine distance (1 - cos sim)
    else:
        distances, _ = knn_index.search(features, k=k)
        if k > 1:
            distances = distances.mean(axis=1)
        distances = np.sqrt(distances)
    return distances.squeeze().reshape(grid_size), grid_size


# --------------------------------------------------------------------------- #
# optimized GPU search (batched DINOv2 forward + torch cosine 1-NN)
# --------------------------------------------------------------------------- #
def load_membank_tensor(membank_path, device, knn_metric):
    """Reconstruct the FAISS bank into a (M, D) GPU tensor.

    The bank was L2-normalised at build time (for L2_normalized), so the
    reconstructed vectors are already unit-norm; we re-normalise defensively.
    """
    index = faiss.read_index(membank_path)
    vecs = index.reconstruct_n(0, index.ntotal).astype("float32")  # (M, D)
    t = torch.from_numpy(vecs).to(device)
    if knn_metric == "L2_normalized":
        t = torch.nn.functional.normalize(t, dim=1)
    return t, index.ntotal, index.d


def extract_features_batch(model, rgb_list, device):
    """Batched DINOv2 patch-token extraction for a list of RGB slices.

    Returns tokens (B, N, D) on GPU and the (uniform) grid_size. All slices are
    resized to the same resolution, so every slice yields the same grid.
    """
    tensors, grid = [], None
    for rgb in rgb_list:
        it, gs = model.prepare_image(rgb)
        tensors.append(it)
        grid = gs
    batch = torch.stack(tensors, dim=0).to(device)
    tokens = model.model.get_intermediate_layers(batch)[0]  # (B, N, D)
    return tokens, grid


def gpu_knn_distance(tokens, membank, knn_metric, chunk):
    """Cosine 1-NN distance per patch on GPU.

    tokens : (B, N, D)   membank : (M, D)
    Returns (B, N) distances. For L2_normalized this equals 1 - max cosine
    similarity, identical to the FAISS `distances/2` path.
    """
    B, N, D = tokens.shape
    q = tokens.reshape(B * N, D)
    if knn_metric == "L2_normalized":
        q = torch.nn.functional.normalize(q, dim=1)
        max_sim = torch.full((B * N,), -1.0, device=q.device)
        for start in range(0, membank.shape[0], chunk):
            mb = membank[start:start + chunk]           # (c, D)
            sim = q @ mb.t()                            # (B*N, c)
            max_sim = torch.maximum(max_sim, sim.max(dim=1).values)
        dist = 1.0 - max_sim
    else:
        # squared L2 to nearest neighbour, then sqrt (matches faiss "L2")
        min_d2 = torch.full((B * N,), float("inf"), device=q.device)
        q2 = (q * q).sum(dim=1, keepdim=True)           # (B*N, 1)
        for start in range(0, membank.shape[0], chunk):
            mb = membank[start:start + chunk]
            d2 = q2 + (mb * mb).sum(dim=1) - 2.0 * (q @ mb.t())
            min_d2 = torch.minimum(min_d2, d2.min(dim=1).values)
        dist = torch.sqrt(torch.clamp(min_d2, min=0.0))
    return dist.reshape(B, N)


# --------------------------------------------------------------------------- #
# build memory bank
# --------------------------------------------------------------------------- #
def build_membank(args):
    assert args.train_raw, "--train_raw is required for build_membank"
    os.makedirs(os.path.dirname(os.path.abspath(args.membank_path)), exist_ok=True)

    model = get_model(args.model_name, args.device, smaller_edge_size=args.resolution)

    vol_paths = list_volume_paths(args.train_raw)
    rng = np.random.default_rng(args.seed)
    rng.shuffle(vol_paths)
    vol_paths = vol_paths[: args.n_ref_volumes]
    print(f"Building memory bank from {len(vol_paths)} reference volumes.")

    run = init_wandb(args, "build_membank", {"n_volumes": len(vol_paths)})

    feats_all = []
    n_slices = 0
    t0 = time.time()
    with torch.inference_mode():
        for vi, vp in enumerate(vol_paths):
            vol, _ = load_volume(vp)
            idxs = axial_slice_indices(vol.shape[2], stride=args.slice_stride,
                                       central_fraction=args.central_fraction)
            for k in idxs:
                s = vol[:, :, k]
                brain = brain_mask_from_slice(s, size=args.resolution)
                if brain.mean() < args.min_brain_frac:
                    continue
                rgb = slice_to_rgb(s, size=args.resolution)
                img_tensor, grid_size = model.prepare_image(rgb)
                features = model.extract_features(img_tensor).astype("float32")
                # keep only brain patches (downsample brain mask to patch grid)
                bm = resize_brain_to_grid(brain, grid_size)
                features = features[bm.flatten()]
                if features.shape[0] == 0:
                    continue
                feats_all.append(features)
                n_slices += 1
            if (vi + 1) % 5 == 0 or vi == len(vol_paths) - 1:
                done = sum(f.shape[0] for f in feats_all)
                print(f"  vol {vi+1}/{len(vol_paths)}  slices={n_slices}  patches={done}")
                if run:
                    run.log({"volumes_done": vi + 1, "slices": n_slices, "patches": done})

    feats_all = np.concatenate(feats_all, axis=0).astype("float32")
    print(f"Total patch features: {feats_all.shape}, took {time.time()-t0:.1f}s")

    if args.knn_metric == "L2_normalized":
        faiss.normalize_L2(feats_all)
    if args.extend:  # an earlier bank first, then the patches of these scans
        feats_all = np.concatenate([load_file(args.extend)["bank"].numpy(), feats_all]).astype("float32")
        print(f"With the earlier bank: {feats_all.shape}")
    index = faiss.IndexFlatL2(feats_all.shape[1])
    index.add(feats_all)
    faiss.write_index(index, args.membank_path)
    # the same features as mirto reads them: copy this file to <weights folder>/anomalydino/model.safetensors
    save_file({"bank": torch.from_numpy(feats_all)}, os.path.splitext(args.membank_path)[0] + ".safetensors")

    meta = {
        "model_name": args.model_name,
        "resolution": args.resolution,
        "knn_metric": args.knn_metric,
        "n_ref_volumes": len(vol_paths),
        "n_slices": n_slices,
        "n_patches": int(feats_all.shape[0]),
        "feat_dim": int(feats_all.shape[1]),
        "train_raw": args.train_raw,
        "slice_stride": args.slice_stride,
        "central_fraction": args.central_fraction,
        "seed": args.seed,
        "build_seconds": time.time() - t0,
    }
    with open(args.membank_path + ".meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved memory bank -> {args.membank_path}")
    if run:
        run.log({"total_patches": int(feats_all.shape[0])})
        run.finish()


def resize_brain_to_grid(brain_mask, grid_size):
    """Downsample a (H,W) brain mask to the patch grid via average pooling."""
    import cv2
    m = brain_mask.astype(np.float32)
    m = cv2.resize(m, (grid_size[1], grid_size[0]), interpolation=cv2.INTER_AREA)
    return m > 0.5


# --------------------------------------------------------------------------- #
# inference
# --------------------------------------------------------------------------- #
def find_seg_path(seg_dir, subject, modality):
    """Match a subject folder name to its binary GT file in seg_dir."""
    cand = os.path.join(seg_dir, f"{subject}_{modality}_seg.nii.gz")
    if os.path.exists(cand):
        return cand
    # fall back: any file starting with the subject id
    for f in os.listdir(seg_dir):
        if f.startswith(subject + "_") and f.endswith("_seg.nii.gz"):
            return os.path.join(seg_dir, f)
    return None


def infer(args):
    assert args.brats_raw and args.seg_dir and args.out_dir, \
        "--brats_raw, --seg_dir and --out_dir are required for infer"
    os.makedirs(args.out_dir, exist_ok=True)
    raw_dir = os.path.join(args.out_dir, "raw_predictions")
    nii_dir = os.path.join(args.out_dir, "nifti")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(nii_dir, exist_ok=True)

    model = get_model(args.model_name, args.device, smaller_edge_size=args.resolution)
    index = faiss.read_index(args.membank_path)
    print(f"Loaded memory bank: {index.ntotal} vectors, dim {index.d}")

    membank_gpu = None
    if args.search_backend == "torch_gpu":
        membank_gpu, m, d = load_membank_tensor(
            args.membank_path, model.device, args.knn_metric)
        print(f"torch_gpu search: memory bank on {model.device} "
              f"({m} x {d}), batch_slices={args.batch_slices}")

    subjects = sorted(
        d for d in os.listdir(args.brats_raw)
        if os.path.isdir(os.path.join(args.brats_raw, d))
    )
    run = init_wandb(args, "infer",
                     {"n_subjects": len(subjects), "modality": args.modality,
                      "search_backend": args.search_backend})

    R = args.resolution
    done, skipped = 0, 0
    t0 = time.time()
    with torch.inference_mode():
        for si, subject in enumerate(subjects):
            out_npz = os.path.join(raw_dir, f"{subject}.npz")
            if os.path.exists(out_npz):
                done += 1
                continue  # resume: skip already-finished subjects

            mod_path = os.path.join(args.brats_raw, subject,
                                    f"{subject}_{args.modality}.nii.gz")
            seg_path = find_seg_path(args.seg_dir, subject, args.modality)
            if not os.path.exists(mod_path) or seg_path is None:
                skipped += 1
                continue

            vol, affine = load_volume(mod_path)
            gt, _ = load_volume(seg_path)
            depth = vol.shape[2]

            # pre-compute per-slice RGB + brain masks
            rgbs = [slice_to_rgb(vol[:, :, k], size=R) for k in range(depth)]
            brains = [brain_mask_from_slice(vol[:, :, k], size=R) for k in range(depth)]

            amaps, gts, sids = [None] * depth, [], []
            if args.search_backend == "torch_gpu":
                # batched DINOv2 forward + GPU cosine 1-NN
                for start in range(0, depth, args.batch_slices):
                    end = min(start + args.batch_slices, depth)
                    tokens, grid = extract_features_batch(
                        model, rgbs[start:end], model.device)
                    dists = gpu_knn_distance(
                        tokens, membank_gpu, args.knn_metric, args.membank_chunk)
                    dists = dists.detach().cpu().numpy().astype("float32")
                    for j, k in enumerate(range(start, end)):
                        d_grid = dists[j].reshape(grid)
                        amap = dists2map(d_grid, (R, R))  # paper: resize+gaussian
                        amap[~brains[k]] = 0.0            # brain-voxel zeroing
                        amaps[k] = amap.astype(np.float32)
            else:
                # original per-slice CPU FAISS path
                for k in range(depth):
                    d_grid, _ = slice_distance_map(
                        model, rgbs[k], index, args.knn_metric, args.k_neighbors)
                    amap = dists2map(d_grid.astype(np.float32), (R, R))
                    amap[~brains[k]] = 0.0
                    amaps[k] = amap.astype(np.float32)

            for k in range(depth):
                gts.append(resize_mask(gt[:, :, k], size=R))
                sids.append(k)

            amaps = np.stack(amaps, axis=0)          # (D, R, R)
            gts = np.stack(gts, axis=0).astype(np.uint8)
            sids = np.asarray(sids, dtype=np.int32)

            # eval input (a separate evaluation script)
            np.savez_compressed(out_npz, anomaly_maps=amaps,
                                gt_masks=gts, slice_ids=sids)

            # continuous heatmap + binary mask as NIfTI (256x256xD, axis order H,W,D)
            heat = np.transpose(amaps, (1, 2, 0))
            brain_vox = heat > 0
            if brain_vox.any():
                thr = np.percentile(heat[brain_vox], args.bin_percentile)
            else:
                thr = 0.0
            binmask = (heat >= thr).astype(np.uint8) * (brain_vox.astype(np.uint8))
            out_affine = np.eye(4)
            nib.save(nib.Nifti1Image(heat.astype(np.float32), out_affine),
                     os.path.join(nii_dir, f"{subject}_heatmap.nii.gz"))
            nib.save(nib.Nifti1Image(binmask.astype(np.uint8), out_affine),
                     os.path.join(nii_dir, f"{subject}_mask.nii.gz"))

            done += 1
            if (si + 1) % 10 == 0 or si == len(subjects) - 1:
                rate = done / max(time.time() - t0, 1e-9)
                print(f"  subj {si+1}/{len(subjects)}  done={done} skipped={skipped} "
                      f"({rate:.2f} subj/s)")
                if run:
                    run.log({"subjects_done": done, "skipped": skipped})

    print(f"Inference finished: {done} subjects, {skipped} skipped, "
          f"{time.time()-t0:.1f}s. Predictions -> {raw_dir}")
    if run:
        run.log({"final_done": done, "final_skipped": skipped})
        run.finish()


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    args = parse_args()
    # restrict to the requested CUDA device
    if args.device.startswith("cuda") and ":" in args.device:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", args.device.split(":")[1])
    if args.mode == "build_membank":
        build_membank(args)
    else:
        infer(args)
