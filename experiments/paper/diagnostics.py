#!/usr/bin/env python
"""Fault injection and diagnostic power (H7), tie audit and spatial randomisation controls.

Known errors are injected into a verified pipeline (flips, transpose, through-plane offsets and
scaling, subject permutation, reference dilation, removal of sub-floor components). D1 to D5 are
computed for every condition; power is estimated from bootstrap cohorts of 30, 60 and all
subjects with a 5 % false-alarm threshold. Controls: tie handling of AUROC and AUPRC, and Dice at
the validation threshold (20 cm3) after shifts, slice permutation and map exchange.

Needs the test data and the score arrays (for the validation thresholds).
Output: injections.csv, diagnostics.csv, diagnostic_power.csv, tie_audit.csv, randomisation.csv.
"""

import itertools
import zlib
from functools import partial

import _common as C
from _common import ev, mv, ndi, np, pd

FLIPS = ["map_flip_lr", "map_flip_ap", "map_transpose_xy", "map_shift_z2", "map_shift_z5", "map_shift_z10",
         "map_scale_z_1.1"]


def dilate_to(g, factor):
    target = g.sum() * factor
    out = g.copy()
    for _ in range(25):
        if out.sum() >= target:
            break
        out = ndi.binary_dilation(out)
    return out


def drop_subfloor(g):
    lab, keep, _ = C.lesion_labels(g)
    return np.isin(lab, keep)


def conditions(m, g, donor, permuted):
    z = np.clip(np.round(np.arange(m.shape[0]) / 1.1).astype(int), 0, m.shape[0] - 1)
    out = {"identity": (m, g), "map_flip_lr": (m[:, ::-1, :], g), "map_flip_ap": (m[:, :, ::-1], g),
           "map_scale_z_1.1": (m[z], g), "ref_dilate_1.5": (m, dilate_to(g, 1.5)),
           "ref_dilate_2.0": (m, dilate_to(g, 2.0)), "ref_drop_subfloor": (m, drop_subfloor(g))}
    if m.shape[1] == m.shape[2]:
        out["map_transpose_xy"] = (np.ascontiguousarray(m.transpose(0, 2, 1)), g)
    for dz in (2, 5, 10):
        out[f"map_shift_z{dz}"] = (np.roll(m, dz, 0), g)
    for fraction, members in permuted.items():
        out[f"perm_id_{fraction}"] = (donor() if members else m, g)
    return out


def measure(m, g, brain, tau, vox):
    pred = (m >= tau) & brain
    tp, pv, gv = int((pred & g).sum()), int(pred.sum()), int(g.sum())
    slices = [k for k in range(len(m)) if brain[k].any()]
    lab, keep, sizes = C.lesion_labels(g)
    pl, n = ndi.label(pred)
    *_, iou, _ = C.match_iou(lab, keep, sizes, pl, n)
    return dict(gt_vox=gv, tp_vox=tp, pred_vox=pv, dice=2 * tp / max(pv + gv, 1),
                auroc_vox=ev.auroc(g[brain], m[brain]), auprc_vox=ev.auprc(g[brain], m[brain]),
                auroc_slice=ev.auroc([g[k].any() for k in slices], [m[k][brain[k]].max() for k in slices]),
                sensitivity=float((iou >= 0.10).sum() / len(keep)) if len(keep) else np.nan,
                fp_cm3=(pv - tp) * vox / 1000.0)


def ordinal_metrics(y, v):
    """AUROC and average precision when tied scores are ordered by their position in the array."""
    y = np.asarray(y, bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return np.nan, np.nan
    rank = np.empty(v.size)
    rank[np.argsort(v, kind="stable")] = np.arange(1, v.size + 1)
    yy = y[np.argsort(-v, kind="stable")]
    ap = float((np.cumsum(yy) / np.arange(1, yy.size + 1.0) * yy).sum() / n1)
    return (rank[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0), ap


def j_dist(d):
    return 1 - d / (2 - d)


def power_table(results, n_boot):
    rng = np.random.default_rng(C.SEED)
    rows = []
    for method, g in results.groupby("method"):
        base = g[g.condition == "identity"].set_index("subject").auroc_vox
        for condition, x in g.groupby("condition"):
            if condition == "identity":
                continue
            x = x.set_index("subject").auroc_vox.reindex(base.index)
            a, b = x.to_numpy(float), base.to_numpy(float)
            for n in sorted({min(30, len(b)), min(60, len(b)), len(b)}):
                stats = {"D1": ([], []), "D3": ([], [])}
                for _ in range(n_boot):
                    i, k = rng.integers(0, len(b), n), rng.integers(0, len(b), n)
                    stats["D1"][0].append(ev.d1_rank_stability(b[i], b[i]))
                    stats["D1"][1].append(ev.d1_rank_stability(b[k], a[k]))
                    stats["D3"][0].append(ev.d3_anti_location(b[i]))
                    stats["D3"][1].append(ev.d3_anti_location(a[k]))
                for diag, (null, alt) in stats.items():
                    if diag == "D1":
                        threshold = np.nanpercentile(null, 5)
                        power = np.mean(np.array(alt) < threshold)
                    else:
                        threshold = np.nanpercentile(null, 95)
                        power = np.mean(np.array(alt) > threshold)
                    rows.append(dict(method=method, condition=condition, diagnostic=diag, n=n,
                                     threshold=threshold, power=power, false_alarm=0.05))
    return rows


def load(args, method, sid):
    g, brain = C.load_masks(args, "test", sid)
    amap, fov = C.load_map(args, "test", sid, method, g.shape)
    return C.normalise(amap, brain), g, brain, fov


def dice_at(x, tau, g, brain):
    return ev.dice((x >= tau) & brain, g)


def main(argv=None):
    p = C.parser(__doc__, data=True, scores=True)
    p.add_argument("--n-boot", type=int, default=1000)
    args = C.parse(p, argv)
    ids = C.subjects(args, "test")
    rng = np.random.default_rng(C.SEED)
    permuted = {f: set(rng.choice(ids, int(round(f / 100 * len(ids))), replace=False)) for f in (5, 20, 50)}
    brains = {s: C.load_masks(args, "test", s)[1] for s in ids}
    area = {s: float(brains[s].sum((1, 2))[brains[s].any((1, 2))].mean()) for s in ids}
    del brains
    by_area = sorted(ids, key=area.get)
    partner = {s: by_area[(i + 1) % len(by_area)] for i, s in enumerate(by_area)}
    injected, ties, random_rows = [], [], []
    for method in C.map_methods(args):
        v = C.load_scores(args.scores, "val", method)
        k = C.select_val(v["tp"][0, 0, 0].astype(float), v["pv"][0, 0].astype(float), v["gt"][0, 0].astype(float),
                         v["hits"][0, 0, 0, 0, 0].astype(float), v["nles"][0, 0].astype(float), args.voxel_mm3, 20)
        if k is None:
            raise SystemExit(f"no feasible validation threshold for {method}")
        tau = C.TAUS[k]

        for i, sid in enumerate(ids):
            m, g, brain, fov = load(args, method, sid)
            donor = partial(load, args, method, ids[(i + 1) % len(ids)])
            cases = conditions(m, g, lambda donor=donor: donor()[0],
                               {f: sid in s for f, s in permuted.items()})
            for name, (mm, gg) in cases.items():
                if mm.shape != g.shape:
                    continue
                injected.append(dict(method=method, subject=sid, condition=name, tau=tau,
                                     **measure(mm, gg, brain, tau, args.voxel_mm3)))
            values, y = m[brain], g[brain]
            _, inverse, count = np.unique(values, return_inverse=True, return_counts=True)
            ordinal_auc, ordinal_ap = ordinal_metrics(y, values)
            ties.append(dict(method=method, subject=sid, tied_share=float((count[inverse] > 1).mean()),
                             outside_fov_share=float((~fov[brain]).mean()),
                             d_auroc=ordinal_auc - ev.auroc(y, values), d_auprc=ordinal_ap - ev.auprc(y, values)))
            zs = np.flatnonzero(brain.any((1, 2)))

            dice_of = partial(dice_at, tau=tau, g=g, brain=brain)
            arms = {"unshifted": dice_of(m)}
            for dz in (2, 5, 10):
                for sign in (1, -1):
                    arms[f"shift_{sign * dz:+d}"] = dice_of(np.roll(m, sign * dz, axis=0))
            perm_rng = np.random.default_rng(zlib.crc32(sid.encode()))
            draws = []
            for _ in range(20):
                x = m.copy()
                x[zs] = m[perm_rng.permutation(zs)]
                draws.append(dice_of(x))
            arms["permuted_within"] = float(np.nanmean(draws))
            other, _, other_brain, _ = load(args, method, partner[sid])
            zb = np.flatnonzero(other_brain.any((1, 2)))
            n = min(len(zs), len(zb))
            x = np.zeros_like(m)
            x[zs[:n]] = other[zb[:n]]
            arms["exchanged_across"] = dice_of(x)
            random_rows += [dict(method=method, subject=sid, arm=a, dice=d) for a, d in arms.items()]
    results = pd.DataFrame(injected)
    diag = []
    base = results[results.condition == "identity"].set_index(["method", "subject"])
    for (method, condition), x in results.groupby(["method", "condition"]):
        x = x.set_index("subject")
        b = base.loc[method].reindex(x.index)
        lhs = np.abs(j_dist(x.dice) - j_dist(b.dice))
        rhs = j_dist(2 * x.tp_vox / np.maximum(x.gt_vox + b.gt_vox, 1))
        row = dict(method=method, condition=condition,
                   **{f"bias_{k}": float((x[k] - b[k]).mean()) for k in
                      ("dice", "auroc_vox", "auprc_vox", "auroc_slice", "sensitivity")},
                   D1=ev.d1_rank_stability(x.auroc_vox, b.auroc_vox), D3=ev.d3_anti_location(x.auroc_vox))
        # the bound of D5 applies where only the reference changed
        row["D5_violations"] = int((lhs > rhs + 1e-9).sum()) if condition.startswith("ref_") else np.nan
        diag.append(row)
    for condition, x in results.groupby("condition"):
        wide = x.pivot_table(index="subject", columns="method", values="auroc_vox")
        for a, b in itertools.combinations(wide.columns, 2):
            pair = wide[[a, b]].dropna()
            diag.append(dict(method=f"{a} vs {b}", condition=condition, D2=ev.d2_cross_method(pair[a], pair[b])))
    for method, x in results.groupby("method"):
        wide = x.pivot_table(index="subject", columns="condition", values="auroc_vox")
        best = wide[[c for c in FLIPS if c in wide]].max(axis=1)
        diag.append(dict(method=method, condition="D4_best_injection", D4=float((best - wide.identity).mean())))
    idx = mv.subject_resamples(len(ids), 10000, C.SEED)
    randomisation = [dict(method=m, arm=a, **C.boot_summary(x.dice.to_numpy(), idx))
                     for (m, a), x in pd.DataFrame(random_rows).groupby(["method", "arm"])]
    C.write(injected, args.results / "injections.csv")
    C.write(diag, args.results / "diagnostics.csv")
    C.write(power_table(results, args.n_boot), args.results / "diagnostic_power.csv")
    C.write(ties, args.results / "tie_audit.csv")
    C.write(randomisation, args.results / "randomisation.csv")


if __name__ == "__main__":
    main()
