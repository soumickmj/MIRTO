#!/usr/bin/env python
"""Post-processing at equal realised burden (Identity 5) and the pruning trade-off (H5).

At the validation threshold tau of the post-processed map:
    Dice_pp(tau) - Dice_plain(tau_m) = [Dice_pp(tau) - Dice_plain(tau)] + [Dice_plain(tau) - Dice_plain(tau_m)]
where tau_m is the plain threshold with the same test mean false-positive volume (interpolated).
The first term is the effect at a fixed threshold, the second the relaxation of the threshold.

Input: score arrays. Output: decomposition.csv, pruning_effect.csv.
"""

import _common as C
from _common import mv, np


def main(argv=None):
    p = C.parser(__doc__, scores=True)
    p.add_argument("--voxel-mm3", type=float, default=1.0)
    p.add_argument("--n-boot", type=int, default=10000)
    args = C.parse(p, argv)
    vox = args.voxel_mm3
    rows, effect = [], []
    for method in C.score_methods(args):
        t = C.load_scores(args.scores, "test", method, args.exclude)
        v = C.load_scores(args.scores, "val", method, args.exclude)
        gt = t["gt"][0, 0].astype(float)
        nles = t["nles"][0, 0].astype(float)
        idx = mv.subject_resamples(len(gt), args.n_boot, C.SEED)
        tp = {a: t["tp"][0, 0, i].astype(float) for i, a in enumerate(C.ARMS)}
        pv = {a: t["pv"][0, i].astype(float) for i, a in enumerate(C.ARMS)}
        hits = {a: t["hits"][0, 0, i, 0, 0].astype(float) for i, a in enumerate(C.ARMS)}
        for budget in C.BUDGETS:
            val = {}
            for i, arm in enumerate(C.ARMS):
                val[arm] = C.select_val(v["tp"][0, 0, i].astype(float), v["pv"][0, i].astype(float),
                                        v["gt"][0, 0].astype(float), v["hits"][0, 0, i, 0, 0].astype(float),
                                        v["nles"][0, 0].astype(float), vox, budget)
            for arm in ("hyst", "hyst+p1"):
                k = val[arm]
                if k is None:
                    continue
                dice_pp = 2 * tp[arm][:, k] / np.maximum(pv[arm][:, k] + gt, 1)
                plain_tau = 2 * tp["global"][:, k] / np.maximum(pv["global"][:, k] + gt, 1)
                target = C.fp_cm3(pv[arm], tp[arm], vox)[:, k].mean()
                matched = C.interpolated_counts(tp["global"], pv["global"], vox, target)
                if matched is None:
                    continue
                plain_m = 2 * matched[0] / np.maximum(matched[1] + gt, 1)
                parts = dict(total=dice_pp - plain_m, fixed_threshold=dice_pp - plain_tau, relaxation=plain_tau - plain_m)
                for term, x in parts.items():
                    for how in ("mean", "median"):
                        rows.append(dict(method=method, budget=budget, arm=arm, term=term, aggregation=how,
                                         tau=C.TAUS[k], matched_fp_cm3=target, **C.boot_summary(x, idx, how)))
            if val["global"] is not None and val["hyst+p1"] is not None:
                a, b = hits["hyst+p1"][:, val["hyst+p1"]], hits["global"][:, val["global"]]
                diff = (a[idx].sum(1) - b[idx].sum(1)) / np.maximum(nles[idx].sum(1), 1)
                lo, hi = mv.percentile_interval(diff)
                base = 2 * tp["global"][:, val["global"]] / np.maximum(pv["global"][:, val["global"]] + gt, 1)
                sens_plain = b.sum() / max(nles.sum(), 1)
                sens_pp = a.sum() / max(nles.sum(), 1)
                effect.append(dict(method=method, budget=budget, baseline_dice=np.nanmean(base),
                                   sensitivity_plain=sens_plain, sensitivity_pruned=sens_pp,
                                   detection_effect=sens_pp - sens_plain, lo=lo, hi=hi))
    C.write(rows, args.results / "decomposition.csv")
    C.write(effect, args.results / "pruning_effect.csv")


if __name__ == "__main__":
    main()
