#!/usr/bin/env python
"""Operating points: validation, test-matched and interpolated thresholds, the threshold-transfer
gap (H6), risk control with its exceedance on test (H8), random calibration/evaluation splits and
the per-scan false-positive volume.

Input: score arrays. Output: operating_points.csv, transfer_gap.csv, risk_control.csv,
random_splits.csv. Post-processing is the plain threshold, support is the full brain.
"""

import _common as C
from _common import ev, mv, np
from scipy.stats import beta


def calibrated(v, budget, vox):
    """Threshold index of every rule that uses the calibration subjects only (None: infeasible)."""
    tp, pv = v["tp"][0, 0, 0].astype(float), v["pv"][0, 0].astype(float)
    n = len(v["subjects"])
    violations = (C.fp_cm3(pv, tp, vox) > budget).sum(0)
    out = {"val24": C.select_val(tp, pv, v["gt"][0, 0].astype(float), v["hits"][0, 0, 0, 0, 0].astype(float),
                                 v["nles"][0, 0].astype(float), vox, budget)}
    for alpha in (0.05, 0.10, 0.20):
        out[f"crc_{alpha:g}"] = C.select_conformal(tp, pv, vox, budget, alpha)
    for alpha in (0.10, 0.20):
        ok = [ev.binomial_ucb(int(k), n, 0.10) <= alpha for k in violations]
        out[f"rcps_{alpha:g}"] = int(np.flatnonzero(ok)[0]) if any(ok) else None
    # label-free: the loss uses the predicted volume, so no reference mask is needed
    volume = (pv * vox / 1000.0 > budget).astype(float)
    ok = n / (n + 1.0) * volume.mean(0) + 1.0 / (n + 1.0) <= 0.10
    out["labelfree_crc_0.1"] = int(np.flatnonzero(np.logical_and.accumulate(ok[::-1])[::-1])[0]) if ok[-1] else None
    return out


def main(argv=None):
    p = C.parser(__doc__, scores=True)
    p.add_argument("--voxel-mm3", type=float, default=1.0)
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--n-splits", type=int, default=1000)
    args = C.parse(p, argv)
    vox = args.voxel_mm3
    points, gaps, risk, splits = [], [], [], []
    for method in C.score_methods(args, baselines=True):
        t = C.load_scores(args.scores, "test", method, args.exclude)
        v = C.load_scores(args.scores, "val", method, args.exclude)
        tp, pv = t["tp"][0, 0, 0].astype(float), t["pv"][0, 0].astype(float)
        gt = t["gt"][0, 0].astype(float)
        fp = C.fp_cm3(pv, tp, vox)
        curve = C.dice_curve(tp, pv, gt)
        n = len(gt)
        idx = mv.subject_resamples(n, args.n_boot, C.SEED)
        for budget in C.BUDGETS:
            rules = calibrated(v, budget, vox)
            rules["testmatched"] = C.select_matched(tp, pv, vox, budget)
            for rule, k in rules.items():
                if k is None:
                    risk.append(dict(method=method, budget=budget, rule=rule, feasible=False))
                    continue
                x = fp[:, k]
                risk.append(dict(method=method, budget=budget, rule=rule, feasible=True, tau=C.TAUS[k],
                                 exceedance=(x > budget).mean(), dice_mean=np.nanmean(curve[:, k]),
                                 fp_mean=x.mean(), fp_median=np.median(x), fp_p95=np.percentile(x, 95),
                                 fp_max=x.max()))
            val, matched = rules["val24"], rules["testmatched"]
            if val is None or matched is None:
                continue
            interp = C.interpolated_counts(tp, pv, vox, budget)
            d_interp = 2 * interp[0] / np.maximum(interp[1] + gt, 1)
            for name, x, k in (("val24", curve[:, val], val), ("testmatched", curve[:, matched], matched),
                               ("interpolated", d_interp, None)):
                for how in ("mean", "median"):
                    points.append(dict(method=method, budget=budget, rule=name, aggregation=how,
                                       tau=C.TAUS[k] if k is not None else np.nan,
                                       realised_fp=fp[:, k].mean() if k is not None else float(budget),
                                       **C.boot_summary(x, idx, how)))
            for name, k in (("val24", val), ("testmatched", matched)):
                num, den = 2 * tp[:, k], pv[:, k] + gt
                lo, hi = mv.percentile_interval(num[idx].sum(1) / den[idx].sum(1))
                points.append(dict(method=method, budget=budget, rule=name, aggregation="pooled", tau=C.TAUS[k],
                                   realised_fp=fp[:, k].mean(), estimate=num.sum() / den.sum(), lo=lo, hi=hi))
            diff = curve[:, matched] - curve[:, val]
            for how in ("mean", "median"):
                gaps.append(dict(method=method, budget=budget, aggregation=how, val_tau=C.TAUS[val],
                                 matched_tau=C.TAUS[matched], realised_fp_at_val=fp[:, val].mean(),
                                 **C.boot_summary(diff, idx, how)))
        loss = (fp > 20).astype(float)
        rng = np.random.default_rng(C.SEED)
        for size in (24, 50, 100):
            if size >= n:
                continue
            exceed, infeasible = [], 0
            for _ in range(args.n_splits):
                perm = rng.permutation(n)
                cal, rest = perm[:size], perm[size:]
                ok = size / (size + 1.0) * loss[cal].mean(0) + 1.0 / (size + 1.0) <= C.ALPHA
                if not ok[-1]:
                    infeasible += 1
                    continue
                k = int(np.flatnonzero(np.logical_and.accumulate(ok[::-1])[::-1])[0])
                exceed.append(loss[rest, k].mean())
            if exceed:
                lo, hi = np.percentile(exceed, [2.5, 97.5])
                # exact law of the exceedance of an indicator loss: Beta(k, n + 1 - k), k = floor(alpha (n + 1))
                k_law = int(np.floor(C.ALPHA * (size + 1)))
                law = beta(k_law, size + 1 - k_law)
                splits.append(dict(method=method, budget=20, calibration_n=size, mean_exceedance=np.mean(exceed),
                                   lo=lo, hi=hi, share_within_alpha=np.mean(np.array(exceed) <= C.ALPHA),
                                   infeasible_splits=infeasible, law_mean=law.mean(), law_lo=law.ppf(0.025),
                                   law_hi=law.ppf(0.975)))
    C.write(points, args.results / "operating_points.csv")
    C.write(gaps, args.results / "transfer_gap.csv")
    C.write(risk, args.results / "risk_control.csv")
    C.write(splits, args.results / "random_splits.csv")


if __name__ == "__main__":
    main()
