#!/usr/bin/env python
"""Lesion-level analyses at the validation threshold: sensitivity by size, missed-lesion overlap,
error modes, label-informed upper bounds and the determinants of detection (H4).

The oedema fraction needs a reference that keeps the BraTS labels (label 2 = oedema) and the T2
contrast needs t2.nii.gz; a predictor that is constant or missing is dropped. Detection models:
logistic regression with a subject-cluster bootstrap, Firth-penalised logistic regression and, if
statsmodels is installed, GEE with exchangeable correlation. The lme4 mixed model of the paper is
in detection_glmm.R and reads lesions.csv.

Also the deletion (purity) rule on every predicted component, sensitivity by post-processing and
under the three lesion definitions.

Needs the data and the score arrays. Output: lesions.csv, lesion_sensitivity.csv,
lesion_definitions.csv, sensitivity_by_post_processing.csv, purity_rule.csv, missed_jaccard.csv,
error_modes.csv, upper_bounds.csv, detection_models.csv.
"""

import itertools

import _common as C
from _common import ev, mv, ndi, np, pd

FEATURES = ["log10_volume", "t2_contrast", "oedema_fraction", "centroid_z_rel"]


def val_threshold(v, budget, vox):
    return C.select_val(v["tp"][0, 0, 0].astype(float), v["pv"][0, 0].astype(float), v["gt"][0, 0].astype(float),
                        v["hits"][0, 0, 0, 0, 0].astype(float), v["nles"][0, 0].astype(float), vox, budget)


def components(pred, gt, lab, sizes):
    """Predicted components: labels, sizes, true-positive voxels and the matched component of
    every reference component (all of them, whatever their size)."""
    every = np.arange(1, len(sizes))
    pl, n = ndi.label(pred)
    size = np.bincount(pl.ravel(), minlength=n + 1)[1:]
    tp = np.bincount(pl[gt], minlength=n + 1)[1:]
    r, c, iou, _ = C.match_iou(lab, every, sizes, pl, n)
    matched = {int(every[i]): (int(j), float(q)) for i, j, q in zip(r, c, iou) if q > 0}
    return pl, size, tp, matched


def best_prefix(sizes, tps, g, cap):
    """Best Dice over components taken in decreasing purity within the false-positive budget."""
    p = t = 0.0
    best = 0.0
    for s, q in sorted(zip(sizes, tps), key=lambda z: -(z[1] / max(z[0], 1))):
        if (p + s) - (t + q) > cap:
            continue
        p, t = p + s, t + q
        best = max(best, 2 * t / max(p + g, 1))
    return best


def lesion_greedy(options, g, cap):
    """One (threshold, component) pair per lesion, chosen greedily by the gain in Dice."""
    p = t = dice = 0.0
    used = set()
    while True:
        step = None
        for lesion, pairs in options.items():
            if lesion in used:
                continue
            for s, q in pairs:
                if (p + s) - (t + q) > cap:
                    continue
                d = 2 * (t + q) / max(p + s + g, 1)
                if d > dice + 1e-12 and (step is None or d > step[0]):
                    step = (d, lesion, s, q)
        if step is None:
            return dice
        dice, lesion, s, q = step
        used.add(lesion)
        p, t = p + s, t + q


def purity_check(size, tp, pred_vox, tp_vox, gt_vox):
    """Deletion identity on every predicted component: removing it raises Dice if and only if its
    purity is below Dice / 2. Returns the number of components and of violations."""
    d = 2 * tp_vox / max(pred_vox + gt_vox, 1)
    violations = 0
    for p, t in zip(size, tp):
        if pred_vox - p + gt_vox <= 0:
            continue
        change = ev.m4_delta_dice_delete(tp_vox, pred_vox, gt_vox, t, p)
        violations += bool(abs(change) > 1e-12 and np.sign(change) != np.sign(d / 2 - t / p))
    return len(size), violations


def logistic(x, y, firth=False, iterations=100):
    """Logistic regression by Newton steps; ``firth`` adds the Jeffreys-prior penalty."""
    b = np.zeros(x.shape[1])
    for _ in range(iterations):
        prob = np.clip(1 / (1 + np.exp(-np.clip(x @ b, -35, 35))), 1e-9, 1 - 1e-9)
        w = prob * (1 - prob)
        info = (x * w[:, None]).T @ x
        score = x.T @ (y - prob)
        if firth:
            half = x * np.sqrt(w)[:, None]
            leverage = np.einsum("ij,jk,ik->i", half, np.linalg.pinv(info), half)
            score = x.T @ (y - prob + leverage * (0.5 - prob))
        step = np.linalg.solve(info + 1e-6 * np.eye(len(b)), score)
        length = np.max(np.abs(step))
        b = b + step / max(1.0, length / 5.0)
        if length < 1e-8:
            break
    return b


def detection_models(table, n_boot):
    rows = []
    for method, g in table[table.budget == 20].groupby("method"):
        g = g[g.stratum != "subfloor"]
        feats = [f for f in FEATURES if g[f].notna().all() and g[f].std() > 0]
        if len(g) < 30 or g.hit.nunique() < 2 or not feats:
            continue
        z = g[feats].to_numpy(float)
        x = np.column_stack([np.ones(len(g)), (z - z.mean(0)) / z.std(0)])
        y = g.hit.to_numpy(float)
        codes, subjects = pd.factorize(g.subject)
        members = [np.flatnonzero(codes == i) for i in range(len(subjects))]
        rng = np.random.default_rng(C.SEED)
        boot = np.array([logistic(x[i], y[i]) for i in
                         (np.concatenate([members[s] for s in rng.integers(0, len(subjects), len(subjects))])
                          for _ in range(n_boot))])
        fits = [("logistic, cluster bootstrap", logistic(x, y), np.percentile(boot, [2.5, 97.5], axis=0))]
        firth = logistic(x, y, firth=True)
        prob = 1 / (1 + np.exp(-np.clip(x @ firth, -35, 35)))
        se = np.sqrt(np.diag(np.linalg.pinv((x * (prob * (1 - prob))[:, None]).T @ x)))
        fits.append(("Firth, Wald interval", firth, np.array([firth - 1.96 * se, firth + 1.96 * se])))
        try:
            import statsmodels.api as sm
        except ImportError:
            print("statsmodels not installed: GEE skipped")
        else:
            fit = sm.GEE(y, x, groups=codes, family=sm.families.Binomial(),
                         cov_struct=sm.cov_struct.Exchangeable()).fit()
            fits.append(("GEE exchangeable", fit.params, np.asarray(fit.conf_int()).T))
        for model, coef, interval in fits:
            for i, f in enumerate(feats, 1):
                rows.append(dict(method=method, model=model, term=f, log_odds_per_sd=coef[i], lo=interval[0][i],
                                 hi=interval[1][i], n_lesions=len(g), n_subjects=len(subjects)))
    return rows


def main(argv=None):
    p = C.parser(__doc__, data=True, scores=True)
    p.add_argument("--n-boot", type=int, default=1000)
    args = C.parse(p, argv)
    ids = C.subjects(args, "test")
    vox = args.voxel_mm3
    lesions, bounds, purity, post, definitions = [], [], [], [], []
    for method in C.map_methods(args):
        t = C.load_scores(args.scores, "test", method, args.exclude)
        v = C.load_scores(args.scores, "val", method, args.exclude)
        position = {s: i for i, s in enumerate(t["subjects"])}
        taus = {b: val_threshold(v, b, vox) for b in C.BUDGETS}
        tp, pv = t["tp"][0, 0, 0].astype(float), t["pv"][0, 0].astype(float)
        gts = t["gt"][0, 0].astype(float)
        fp = C.fp_cm3(pv, tp, vox)
        curve = C.dice_curve(tp, pv, gts)
        arm_taus = {arm: C.select_val(v["tp"][0, 0, a].astype(float), v["pv"][0, a].astype(float),
                                      v["gt"][0, 0].astype(float), v["hits"][0, 0, a, 0, 0].astype(float),
                                      v["nles"][0, 0].astype(float), vox, 20)
                    for a, arm in enumerate(C.ARMS)}
        if taus[20] is not None:
            for li, definition in enumerate(C.LDEFS):
                hit = t["hits"][0, 0, 0, li, 0][:, taus[20]].sum()
                total = t["nles"][0, li].sum()
                definitions.append(dict(method=method, definition=definition, lesions=int(total), hits=int(hit),
                                        sensitivity=hit / total if total else np.nan))
        for sid in ids:
            gt, brain = C.load_masks(args, "test", sid)
            amap, _ = C.load_map(args, "test", sid, method, gt.shape)
            m = C.normalise(amap, brain)
            raw = C.volume(args.data / "test" / sid / "ref.nii.gz")
            t2 = C.optional(args, "test", sid, "t2.nii.gz")
            lab, keep, sizes = C.lesion_labels(gt)
            every = np.arange(1, len(sizes))
            zb = np.flatnonzero(brain.any((1, 2)))
            healthy_median = float(np.median(m[brain & ~gt]))
            static = {}
            for lid in every:
                mask = lab == lid
                zs = np.flatnonzero(mask.any((1, 2)))
                contrast = np.nan
                if t2 is not None:
                    around = t2[zs][(brain & ~gt)[zs]]
                    if around.size and np.median(around) > 0:
                        contrast = float(np.median(t2[mask]) / np.median(around))
                z_centre = float(ndi.center_of_mass(mask)[0])
                static[lid] = dict(
                    log10_volume=float(np.log10(max(sizes[lid] * vox, 1.0))), t2_contrast=contrast,
                    oedema_fraction=float((raw[mask] == 2).mean()) if raw.max() > 1 else np.nan,
                    centroid_z_rel=(z_centre - zb[0]) / max(zb[-1] - zb[0], 1),
                    max_score=float(m[mask].max()),
                    stratum="subfloor" if sizes[lid] < C.FLOOR_VOX else
                    ("small" if sizes[lid] * vox < C.SMALL_MM3 else "large"))
            # candidate (size, true-positive) pairs per lesion over a coarse threshold grid
            options = {}
            for k in range(2, len(C.TAUS), 2):
                _, size, ctp, matched = components((m >= C.TAUS[k]) & brain, gt, lab, sizes)
                for lid, (cid, _) in matched.items():
                    options.setdefault(lid, []).append((size[cid - 1], ctp[cid - 1]))
            i = position[sid]
            branch = C.most_persistent_branch(m, brain)
            for arm, k in arm_taus.items():
                if k is None:
                    continue
                pred = C.predict(m, brain, arm, C.TAUS[k], branch)
                _, _, _, matched = components(pred, gt, lab, sizes)
                for lid in every:
                    post.append(dict(method=method, arm=arm, stratum=static[lid]["stratum"],
                                     **{f"hit_iou{int(100 * q)}": int(matched.get(lid, (0, 0.0))[1] >= q)
                                        for q in (0.10, 0.25, 0.50)}))
            for budget, k in taus.items():
                if k is None:
                    continue
                pred = (m >= C.TAUS[k]) & brain
                pl, size, ctp, matched = components(pred, gt, lab, sizes)
                n, bad = purity_check(size, ctp, int(pred.sum()), int((pred & gt).sum()), int(gt.sum()))
                purity.append(dict(method=method, budget=budget, subject=sid, components=n, violations=bad))
                detected = []
                for lid in every:
                    cid, iou = matched.get(lid, (0, 0.0))
                    hit = bool(iou >= 0.10)
                    coverage = float((pl[lab == lid] == cid).mean()) if cid else 0.0
                    lesions.append(dict(method=method, budget=budget, subject=sid, lesion=int(lid), tau=C.TAUS[k],
                                        lesion_vox=int(sizes[lid]), hit=int(hit), iou=iou, coverage=coverage,
                                        matched=int(bool(cid)), healthy_median=healthy_median, **static[lid]))
                    if hit and lid in keep:
                        detected.append((sizes[lid], coverage))
                cap = budget * 1000.0 / vox
                g = gts[i]
                feasible = fp[i] <= budget
                found = sum(s for s, _ in detected)
                for name, value in (
                        ("validation_threshold", curve[i, k]),
                        ("per_subject_threshold", np.nanmax(curve[i][feasible]) if feasible.any() else np.nan),
                        ("per_subject_threshold_uncapped", np.nanmax(curve[i])),
                        ("per_lesion_threshold", lesion_greedy(options, g, cap)),
                        ("component_selection", best_prefix(size, ctp, g, cap)),
                        ("boundary_replacement", 2 * found / max(found + g, 1))):
                    bounds.append(dict(method=method, budget=budget, subject=sid, bound=name, dice=value,
                                       coverage=float(np.mean([c for _, c in detected])) if detected else np.nan))
    table = pd.DataFrame(lesions)
    sens, modes, jaccard = [], [], []
    for (method, budget), g in table.groupby(["method", "budget"]):
        above = g[g.stratum != "subfloor"]
        for stratum, x in (("above_floor", above), ("small", above[above.stratum == "small"]),
                           ("large", above[above.stratum == "large"]), ("all_components", g),
                           ("subfloor", g[g.stratum == "subfloor"])):
            sens.append(dict(method=method, budget=budget, stratum=stratum, n=len(x), hits=int(x.hit.sum()),
                             sensitivity=x.hit.mean() if len(x) else np.nan))
        kind = np.select([above.hit == 1, above.max_score < above.healthy_median, above.matched == 0],
                         ["detected", "missed: no evidence", "missed: evidence not selected"],
                         "missed: selected, poorly delineated")
        for name, n in pd.Series(kind).value_counts().items():
            modes.append(dict(method=method, budget=budget, mode=name, n=int(n), share=n / len(above)))
    for budget, g in table[table.stratum != "subfloor"].groupby("budget"):
        missed = {m: set(zip(x[x.hit == 0].subject, x[x.hit == 0].lesion)) for m, x in g.groupby("method")}
        for a, b in itertools.combinations(sorted(missed), 2):
            union = missed[a] | missed[b]
            jaccard.append(dict(budget=budget, a=a, b=b,
                                jaccard=len(missed[a] & missed[b]) / len(union) if union else np.nan))
    upper = []
    frame = pd.DataFrame(bounds)
    for (method, budget), g in frame.groupby(["method", "budget"]):
        wide = g.pivot_table(index="subject", columns="bound", values="dice", dropna=False)
        idx = mv.subject_resamples(len(wide), 10000, C.SEED)
        for name in wide.columns:
            gain = (wide[name] - wide["validation_threshold"]).to_numpy()
            upper.append(dict(method=method, budget=budget, bound=name, dice=wide[name].mean(),
                              coverage_in_detected=g[g.bound == name].coverage.mean(),
                              **{f"gain_{k}": x for k, x in C.boot_summary(gain, idx).items()}))
    C.write(lesions, args.results / "lesions.csv")
    C.write(pd.DataFrame(purity).groupby(["method", "budget"])[["components", "violations"]].sum()
            .reset_index().to_dict("records"), args.results / "purity_rule.csv")
    by_arm = []
    for (method, arm), g in pd.DataFrame(post).groupby(["method", "arm"]):
        above = g[g.stratum != "subfloor"]
        for stratum, x in (("above_floor", above), ("small", above[above.stratum == "small"]),
                           ("large", above[above.stratum == "large"]), ("all_components", g)):
            by_arm.append(dict(method=method, arm=arm, stratum=stratum, n=len(x),
                               **{k: x[k].mean() for k in ("hit_iou10", "hit_iou25", "hit_iou50")}))
    C.write(by_arm, args.results / "sensitivity_by_post_processing.csv")
    C.write(definitions, args.results / "lesion_definitions.csv")
    C.write(sens, args.results / "lesion_sensitivity.csv")
    C.write(jaccard, args.results / "missed_jaccard.csv")
    C.write(modes, args.results / "error_modes.csv")
    C.write(upper, args.results / "upper_bounds.csv")
    C.write(detection_models(table, args.n_boot), args.results / "detection_models.csv")


if __name__ == "__main__":
    main()
