#!/usr/bin/env python
"""Paired comparisons of the models with each other and with the intensity baselines (H3), for
Dice, voxel AUROC and voxel AUPRC, with Holm adjustment within declared families, plus slice-score
summaries (maximum, 99th percentile and mean per slice need --data).

Families: Dice model pairs (per threshold rule and aggregation), Dice model against baseline (the
same), voxel metric pairs (mean and median together; pooled alone), voxel against baseline (per
aggregation). Leave subjects out with --exclude for a sensitivity analysis.

Input: score arrays. Output: reference_values.csv, contrasts.csv, holm_families.csv, slice_summaries.csv.
"""

import itertools
from pathlib import Path

import _common as C
from _common import ev, mv, np, pd
from multiverse_analysis import ap_hist, auc_hist


def per_subject(t, v, rule, budget, vox):
    """Numerator and denominator of per-subject Dice under one threshold rule."""
    tp, pv = t["tp"][0, 0, 0].astype(float), t["pv"][0, 0].astype(float)
    gt = t["gt"][0, 0].astype(float)
    if rule == "val24":
        k = C.select_val(v["tp"][0, 0, 0].astype(float), v["pv"][0, 0].astype(float), v["gt"][0, 0].astype(float),
                         v["hits"][0, 0, 0, 0, 0].astype(float), v["nles"][0, 0].astype(float), vox, budget)
    else:
        k = C.select_matched(tp, pv, vox, budget)
    if k is None:
        return None
    if rule == "interpolated":
        a, b = C.interpolated_counts(tp, pv, vox, budget)
        return 2 * a, b + gt
    return 2 * tp[:, k], pv[:, k] + gt


def value(data, idx, how):
    """Cohort value of one scorer on the subjects ``idx``."""
    if data[0] == "ratio":
        _, num, den = data
        if how == "pooled":
            return num[idx].sum() / den[idx].sum()
        x = num[idx] / np.where(den[idx] > 0, den[idx], np.nan)
    else:
        _, x, hp, hn, fn = data
        if how == "pooled":
            return fn(hp[idx].sum(0), hn[idx].sum(0))
        x = x[idx]
    return (np.nanmean if how == "mean" else np.nanmedian)(x)


def family(metric, pair, variant, how):
    if metric == "dice":
        return f"{'dice_pairs' if pair else 'dice_baselines'}|{variant}|{how}"
    if pair:
        return "voxel_pairs|" + ("pooled" if how == "pooled" else "mean+median")
    return f"voxel_baselines|{how}"


def slice_summaries(args, methods, n_boot):
    """Slice-level AUROC when a slice is summarised by its maximum, 99th percentile or mean."""
    funcs = {"max": np.max, "q99": lambda x: np.quantile(x, 0.99), "mean": np.mean}
    ids = C.subjects(args, "test")
    rows = []
    idx = mv.subject_resamples(len(ids), n_boot, C.SEED)
    for method in methods:
        per = {k: [] for k in funcs}
        for sid in ids:
            gt, brain = C.load_masks(args, "test", sid)
            amap, _ = C.load_map(args, "test", sid, method, gt.shape)
            m = C.normalise(amap, brain)
            z = [k for k in range(len(m)) if brain[k].any()]
            y = np.array([(gt[k] & brain[k]).any() for k in z])
            for name, f in funcs.items():
                per[name].append(ev.auroc(y, np.array([f(m[k][brain[k]]) for k in z])))
        for name, x in per.items():
            for how in ("mean", "median"):
                rows.append(dict(method=method, summary=name, aggregation=how, **C.boot_summary(x, idx, how)))
    return rows


def main(argv=None):
    p = C.parser(__doc__, scores=True)
    p.add_argument("--voxel-mm3", type=float, default=1.0)
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--data", dest="slices_from", default=None, help="data folder; adds the slice-summary table")
    p.add_argument("--maps", default="maps")
    args = C.parse(p, argv)
    methods = C.score_methods(args, baselines=True)
    scores = {m: (C.load_scores(args.scores, "test", m, args.exclude),
                  C.load_scores(args.scores, "val", m, args.exclude)) for m in methods}
    n = len(scores[methods[0]][0]["subjects"])
    idx = mv.subject_resamples(n, args.n_boot, C.SEED)
    models = [m for m in methods if m not in C.BASELINES]
    pairs = [(a, b, True) for a, b in itertools.combinations(models, 2)]
    pairs += [(b, m, False) for b in methods if b in C.BASELINES for m in models]
    cells = [("dice", rule, budget) for rule in ("val24", "testmatched", "interpolated") for budget in C.BUDGETS]
    cells += [("auroc_vox", "-", 0), ("auprc_vox", "-", 0)]
    levels, rows = [], []
    for metric, variant, budget in cells:
        data = {}
        for m in methods:
            t, v = scores[m]
            if metric == "dice":
                pair = per_subject(t, v, variant, budget, args.voxel_mm3)
                if pair is not None:
                    data[m] = ("ratio", *pair)
            else:
                key, fn = ("au", auc_hist) if metric == "auroc_vox" else ("ap", ap_hist)
                data[m] = ("free", t[key][0, 0], t["hp"][0, 0], t["hn"][0, 0], fn)
        for how in C.AGGS:
            point = {m: value(d, np.arange(n), how) for m, d in data.items()}
            boot = {m: np.array([value(d, i, how) for i in idx]) for m, d in data.items()}
            for m in data:
                lo, hi = mv.percentile_interval(boot[m])
                levels.append(dict(metric=metric, variant=variant, budget=budget, aggregation=how, method=m,
                                   estimate=point[m], lo=lo, hi=hi))
            for a, b, is_pair in pairs:
                if a not in data or b not in data:
                    continue
                d = boot[a] - boot[b]
                d = d[np.isfinite(d)]
                est = point[a] - point[b]
                lo, hi = mv.percentile_interval(d)
                rows.append(dict(metric=metric, variant=variant, budget=budget, aggregation=how, a=a, b=b,
                                 estimate=est, lo=lo, hi=hi, p_boot=mv.bootstrap_p(est, d),
                                 family=family(metric, is_pair, variant, how)))
    table = pd.DataFrame(rows)
    table["p_holm"] = table.groupby("family").p_boot.transform(lambda s: mv.holm(s.to_numpy()))
    table["within_0.05"] = (table.lo >= -0.05) & (table.hi <= 0.05)
    C.write(levels, args.results / "reference_values.csv")
    C.write(table.to_dict("records"), args.results / "contrasts.csv")
    summary = [dict(family=name, contrasts=len(g), raw_below_0_05=int((g.p_boot < 0.05).sum()),
                    holm_below_0_05=int((g.p_holm < 0.05).sum())) for name, g in table.groupby("family")]
    C.write(summary, args.results / "holm_families.csv")
    if args.slices_from:
        args.data = Path(args.slices_from)
        C.write(slice_summaries(args, methods, args.n_boot), args.results / "slice_summaries.csv")


if __name__ == "__main__":
    main()
