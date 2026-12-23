#!/usr/bin/env python
"""Per-subject counts behind every later analysis.

For each split and method: confusion counts and lesion hits at 201 thresholds (three
post-processing arms, up to three references, two supports, three lesion definitions, four hit
criteria), threshold-free voxel metrics, score histograms and the slice table.
The baselines ``t2`` and ``flair`` are scored in the same way if the files are present.

Output: <results>/scores/<split>__<method>.npz
"""

from concurrent.futures import ProcessPoolExecutor
from functools import partial

import _common as C
from _common import ev, ndi, np


def slice_stats(score, gt, area):
    """Marginal and area-quintile-stratified slice-level AUROC."""
    if not len(score):
        return np.nan, np.nan
    y = gt.astype(bool)
    return ev.auroc(y, score), stratified(y, score, area)


def stratified(y, score, area):
    """Within-quintile AUROC of slice scores, weighted by n_pos * n_neg of the stratum."""
    import pandas as pd

    q = np.nan_to_num(np.asarray(pd.qcut(area, 5, labels=False, duplicates="drop"), float), nan=-1)
    num = den = 0.0
    for level in np.unique(q):
        m = q == level
        if y[m].sum() == 0 or (~y[m]).sum() == 0:
            continue
        w = float(y[m].sum() * (~y[m]).sum())
        num += w * ev.auroc(y[m], score[m])
        den += w
    return num / den if den else np.nan


def score_subject(sid, args, split, method, refs):
    gt, brain = C.load_masks(args, split, sid)
    amap, fov = C.load_map(args, split, sid, method, gt.shape)
    baseline = method in C.BASELINES
    references = {"C": gt}
    for name, folder in (("B", "own_ref"), ("RT", "rt_ref")):
        if name in refs and not baseline:
            references[name] = C.optional(args, split, sid, folder, f"{method}.nii.gz") > 0
    R, U, A, L, K, T = len(refs), 2, 3, 3, 4, len(C.TAUS)
    out = dict(tp=np.full((R, U, A, T), -1, np.int64), pv=np.zeros((U, A, T), np.int64),
               gt=np.full((R, U), -1, np.int64), nles=np.zeros((R, L), np.int64),
               hits=np.zeros((R, U, A, L, K, T), np.int32), au=np.full((R, U), np.nan), ap=np.full((R, U), np.nan),
               hp=np.zeros((R, U, C.NBIN), np.int64), hn=np.zeros((R, U, C.NBIN), np.int64),
               slm=np.full((R, U), np.nan), sla=np.full((R, U), np.nan))
    labels = {}
    for r, name in enumerate(refs):
        if name in references:
            for li, (_, structure, floor) in enumerate(C.LESION_DEFS):
                labels[r, li] = C.lesion_labels(references[name], structure, floor)
                out["nles"][r, li] = len(labels[r, li][1])
    slices = []
    for u, support in enumerate((brain, brain & fov)):
        if not support.any():
            continue
        m = C.normalise(amap, support)
        z = np.flatnonzero(support.reshape(len(support), -1).any(1))
        area = support.reshape(len(support), -1).sum(1)[z].astype(float)
        score = np.array([m[k][support[k]].max() for k in z])
        present = np.full((R, len(z)), -1, np.int8)
        for r, name in enumerate(refs):
            if name not in references:
                continue
            ref = references[name]
            present[r] = [(ref[k] & support[k]).any() for k in z]
            y, v = ref[support], m[support]
            out["au"][r, u], out["ap"][r, u] = ev.auroc(y, v), ev.auprc(y, v)
            out["hp"][r, u] = np.histogram(v[y], bins=C.NBIN, range=(0.0, 1.0))[0]
            out["hn"][r, u] = np.histogram(v[~y], bins=C.NBIN, range=(0.0, 1.0))[0]
            out["slm"][r, u], out["sla"][r, u] = slice_stats(score, present[r], area)
            out["gt"][r, u] = int((ref & support).sum())
        slices.append(dict(support=np.full(len(z), u), z=z, brain=area, rel=(z - z[0]) / max(z[-1] - z[0], 1),
                           score=score, gt=present))
        branch = C.most_persistent_branch(m, support)
        for a, arm in enumerate(C.ARMS):
            for t, tau in enumerate(C.TAUS):
                pred = C.predict(m, support, arm, float(tau), branch)
                out["pv"][u, a, t] = pred.sum()
                for r, name in enumerate(refs):
                    if name in references:
                        out["tp"][r, u, a, t] = (pred & references[name]).sum()
                if not out["pv"][u, a, t]:
                    continue
                comps = {6: ndi.label(pred, structure=C.S6), 26: ndi.label(pred, structure=C.S26)}
                for (r, li), (lab, keep, sizes) in labels.items():
                    pl, n = comps[26 if li == 1 else 6]
                    *_, iou, any_overlap = C.match_iou(lab, keep, sizes, pl, n)
                    out["hits"][r, u, a, li, :, t] = [(iou >= 0.10).sum(), (iou >= 0.25).sum(),
                                                      (iou >= 0.50).sum(), any_overlap]
    out["slices"] = {k: np.concatenate([s[k] for s in slices], axis=-1) for k in slices[0]}
    return out


def available_refs(args, split, method, ids):
    refs = ["C"]
    if method not in C.BASELINES:
        for name, folder in (("B", "own_ref"), ("RT", "rt_ref")):
            if all((args.data / split / s / folder / f"{method}.nii.gz").exists() for s in ids):
                refs.append(name)
    return refs


def stack(results, ids, refs):
    """Arrange the per-subject results with the subject axis where the analyses expect it."""
    axis = dict(tp=3, pv=2, gt=2, nles=2, hits=5, au=2, ap=2, hp=2, hn=2, slm=2, sla=2)
    out = {k: np.stack([r[k] for r in results], axis=a) for k, a in axis.items()}
    out["subjects"] = np.array(ids)
    out["refs"] = np.array(refs)
    for key in results[0]["slices"]:
        out["sl_" + key] = np.concatenate([r["slices"][key] for r in results], axis=-1)
    out["sl_subject"] = np.concatenate([np.full(len(r["slices"]["z"]), i) for i, r in enumerate(results)])
    return out


def main(argv=None):
    p = C.parser(__doc__, data=True)
    p.add_argument("--splits", nargs="+", default=["val", "test"])
    p.add_argument("--jobs", type=int, default=1, help="parallel processes")
    args = C.parse(p, argv)
    out_dir = args.results / "scores"
    out_dir.mkdir(exist_ok=True)
    for split in args.splits:
        ids = C.subjects(args, split)
        methods = C.map_methods(args, split)
        methods += [b for b in C.BASELINES
                    if b not in methods and all((args.data / split / s / f"{b}.nii.gz").exists() for s in ids)]
        for method in methods:
            refs = available_refs(args, split, method, ids)
            work = partial(score_subject, args=args, split=split, method=method, refs=refs)
            if args.jobs > 1:
                with ProcessPoolExecutor(args.jobs) as pool:
                    results = list(pool.map(work, ids))
            else:
                results = [work(s) for s in ids]
            np.savez_compressed(out_dir / f"{split}__{method}.npz", **stack(results, ids, refs))
            print(f"scored {split} {method}: {len(ids)} subjects, references {refs}", flush=True)


if __name__ == "__main__":
    main()
