"""Evaluator for unsupervised anomaly segmentation: metrics, gates, diagnostics and estimators.

All functions are pure: they take arrays or small mappings, perform no input or output and
depend on no project paths.

Contents
--------
* primitive, tie-aware metrics (AUROC, average precision, Dice, Jaccard distance);
* the gates G1 to G6 and the registration gate G1' (:func:`g1_prime`);
* the location diagnostics D1 to D5;
* risk control (conformal risk control and RCPS);
* covariate-adjusted AROC (Janes and Pepe);
* the identities for the change in Dice when a component is deleted or added.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import beta as _beta
from scipy.stats import rankdata

TOL = 1e-6


# ---------------------------------------------------------------- primitive metrics (tie-aware)
def auroc(y, s):
    """Area under the ROC curve with midranks, so that tied scores share a rank.

    Returns ``nan`` if only one class is present.
    """
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, float)
    n1 = int(y.sum())
    n0 = int(y.size - n1)
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def auprc(y, s):
    """Average precision, with all tied scores collapsed to one threshold.

    Returns ``nan`` if there is no positive.
    """
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, float)
    o = np.argsort(-s, kind="stable")
    y = y[o]
    s = s[o]
    tp = np.cumsum(y)
    fp = np.cumsum(~y)
    last = np.r_[s[1:] != s[:-1], True]  # one threshold per distinct score
    tp = tp[last]
    fp = fp[last]
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    rec = tp / n_pos
    prec = tp / (tp + fp)
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def dice(a, b):
    """Dice overlap of two binary masks (1.0 if both are empty)."""
    a = np.asarray(a).astype(bool)
    b = np.asarray(b).astype(bool)
    d = int(a.sum() + b.sum())
    return 1.0 if d == 0 else float(2.0 * np.logical_and(a, b).sum() / d)


def jaccard_dist(a, b):
    """Jaccard distance of two binary masks (0.0 if both are empty)."""
    a = np.asarray(a).astype(bool)
    b = np.asarray(b).astype(bool)
    u = int(np.logical_or(a, b).sum())
    return 0.0 if u == 0 else float(1.0 - np.logical_and(a, b).sum() / u)


def matched_dice_ratio(r):
    """Dice of a prediction lying inside the reference, with ``r = |pred| / |reference|``."""
    return 2.0 * r / (1.0 + r)


def burden_cm3(n_vox, vox_mm3):
    """Volume in cm3 of ``n_vox`` voxels of ``vox_mm3`` cubic millimetres each."""
    return float(n_vox) * float(vox_mm3) / 1000.0


def voxel_volume_check(declared_mm3, true_mm3, tol=1e-3):
    """Compare the declared voxel volume with the true one.

    Returns ``ok``, the ratio true/declared and the resulting error of burdens in per cent.
    """
    ratio = float(true_mm3) / float(declared_mm3)
    return dict(ok=bool(abs(ratio - 1.0) <= tol), ratio=ratio, burden_error_pct=100.0 * (ratio - 1.0))


# ---------------------------------------------------------------- gates G1 to G6
def centroid_mm(m, spacing):
    """Centroid of a binary mask in millimetres."""
    idx = np.argwhere(np.asarray(m).astype(bool))
    return idx.mean(0) * np.asarray(spacing, float)


def g1_registration(ref_T, gt_canon, spacing, inflated=False, max_centroid_mm=3.0, min_cov=0.95, min_dice=0.95):
    """G1: a method's transformed reference against the canonical ground truth.

    The Dice condition is waived only where the reference is volume-inflated by construction
    (``inflated=True``). The fixed overlap condition of this gate also rejects some correct
    registrations; :func:`g1_prime` is the gate that replaces it.
    """
    c = float(np.linalg.norm(centroid_mm(ref_T, spacing) - centroid_mm(gt_canon, spacing)))
    g = np.asarray(gt_canon).astype(bool)
    cov = float(np.logical_and(np.asarray(ref_T).astype(bool), g).sum() / max(int(g.sum()), 1))
    d = dice(ref_T, gt_canon)
    ok = (c <= max_centroid_mm) and (cov >= min_cov) and (inflated or d >= min_dice)
    return dict(ok=bool(ok), centroid_mm=c, coverage=cov, dice=d, inflated=bool(inflated))


def g2_reference_identity(sha_by_method, index_sha):
    """G2: every method was scored against the reference with checksum ``index_sha``."""
    bad = {m: s for m, s in sha_by_method.items() if s != index_sha}
    return dict(ok=not bad, mismatches=bad)


def g3_split_disjoint(reported_ids, val_ids, holdout_ids=()):
    """G3: no validation or hold-out subject appears among the reported subjects."""
    leak = sorted(set(reported_ids) & (set(val_ids) | set(holdout_ids)))
    return dict(ok=not leak, n_reported=len(set(reported_ids)), leaked=leak)


def g4_threshold_invariance(rows, tol=1e-9):
    """G4: AUROC and AUPRC do not move with the threshold or the post-processing.

    ``rows`` are dictionaries with the keys ``method``, ``rule``, ``arm``, ``tau``, ``auroc``
    and ``auprc``; rows are grouped by ``(method, rule)``.
    """
    cells = {}
    for r in rows:
        cells.setdefault((r["method"], r["rule"]), []).append(r)
    bad = []
    for k, v in cells.items():
        for m in ("auroc", "auprc"):
            x = np.array([r[m] for r in v], float)
            sp = float(np.nanmax(x) - np.nanmin(x))
            if sp > tol:
                bad.append(dict(cell=k, metric=m, spread=sp))
    return dict(ok=not bad, violations=bad)


def g5_dice_identity(tp, n_pred, n_gt, vol_dice, tol=TOL):
    """G5: reported volume Dice equals ``2 tp / (n_pred + n_gt)`` within ``tol``."""
    tp = np.asarray(tp, float)
    n_pred = np.asarray(n_pred, float)
    n_gt = np.asarray(n_gt, float)
    den = n_pred + n_gt
    d = np.where(den > 0, 2.0 * tp / np.where(den > 0, den, 1.0), 1.0)
    err = np.abs(d - np.asarray(vol_dice, float))
    return dict(ok=bool(np.nanmax(err) <= tol), max_abs_err=float(np.nanmax(err)))


def g6_bijection(pairs, n_hits_per_volume=None):
    """G6: component-to-lesion matching is one-to-one and agrees with the hit count."""
    comps = [p[0] for p in pairs]
    les = [p[1] for p in pairs]
    ok = len(set(comps)) == len(comps) and len(set(les)) == len(les)
    out = dict(ok=bool(ok), n_pairs=len(pairs))
    if n_hits_per_volume is not None:
        out["hits_match"] = bool(len(pairs) == n_hits_per_volume)
        out["ok"] = bool(ok and out["hits_match"])
    return out


def match_components(pred_labels, gt_labels, iou_thr=0.10):
    """One-to-one (maximum total IoU) matching of predicted components to lesions.

    Returns a list of ``(pred_id, gt_id, iou)`` for the matched pairs with ``iou >= iou_thr``.
    """
    pl = np.asarray(pred_labels)
    gl = np.asarray(gt_labels)
    ps = [int(v) for v in np.unique(pl) if v]
    gs = [int(v) for v in np.unique(gl) if v]
    if not ps or not gs:
        return []
    overlap = np.zeros((len(ps), len(gs)))
    for i, p in enumerate(ps):
        pm = pl == p
        for j, g in enumerate(gs):
            gm = gl == g
            inter = int(np.logical_and(pm, gm).sum())
            if inter:
                overlap[i, j] = inter / float(np.logical_or(pm, gm).sum())
    r, c = linear_sum_assignment(-overlap)
    return [(ps[i], gs[j], float(overlap[i, j])) for i, j in zip(r, c) if overlap[i, j] >= iou_thr]


def above_floor_sensitivity(hit, size_vox, floor_vox):
    """Lesion sensitivity over the lesions of at least ``floor_vox`` voxels."""
    hit = np.asarray(hit).astype(bool)
    size_vox = np.asarray(size_vox, float)
    keep = size_vox >= float(floor_vox)
    if keep.sum() == 0:
        return float("nan")
    return float(hit[keep].sum() / keep.sum())


def all_component_sensitivity(hit):
    """Fraction of all reference components hit, including those below the size floor."""
    hit = np.asarray(hit).astype(bool)
    return float(hit.mean()) if hit.size else float("nan")


# ---------------------------------------------------------------- diagnostics D1 to D5
def d1_rank_stability(auroc_identity, auroc_injected):
    """D1: Spearman correlation of per-subject AUROC before and after an injected fault."""
    a = rankdata(np.asarray(auroc_identity, float))
    b = rankdata(np.asarray(auroc_injected, float))
    return float(np.corrcoef(a, b)[0, 1])


def d2_cross_method(auroc_a, auroc_b):
    """D2: rank correlation of per-subject AUROC between two methods."""
    return d1_rank_stability(auroc_a, auroc_b)


def d3_anti_location(auroc_subjects):
    """D3: share of subjects whose AUROC is below 0.5."""
    return float(np.mean(np.asarray(auroc_subjects, float) < 0.5))


def d4_transform_scan(identity, injected_by_name):
    """D4: the injected transform with the highest mean score, and its gain over the identity."""
    best = max(injected_by_name.items(), key=lambda kv: float(np.mean(kv[1])))
    return dict(best=best[0], delta=float(np.mean(best[1]) - np.mean(identity)))


def d5_jaccard_bound(P, ref, ref2, tol=1e-12):
    """D5: ``|d(P, ref) - d(P, ref2)| <= d(ref, ref2)`` for the Jaccard distance ``d``."""
    lhs = abs(jaccard_dist(P, ref) - jaccard_dist(P, ref2))
    rhs = jaccard_dist(ref, ref2)
    return dict(ok=bool(lhs <= rhs + tol), lhs=lhs, rhs=rhs)


# ---------------------------------------------------------------- risk control
def assert_disjoint(cal_ids, eval_ids):
    """Raise ``ValueError`` if calibration and evaluation subjects overlap."""
    both = sorted(set(cal_ids) & set(eval_ids))
    if both:
        raise ValueError("calibration and evaluation sets overlap on %d subjects: %s" % (len(both), both[:5]))
    return True


def crc(lam_grid, loss_by_lambda, alpha):
    """Conformal risk control.

    ``loss_by_lambda`` has shape ``(n_calibration, n_lambda)``, takes values in [0, 1] and is
    non-increasing along the grid. Returns the first grid value whose finite-sample bound
    ``n / (n + 1) * mean_loss + 1 / (n + 1) <= alpha`` holds, or ``None``.
    """
    loss = np.asarray(loss_by_lambda, float)
    n = loss.shape[0]
    bound = (n / (n + 1.0)) * loss.mean(0) + 1.0 / (n + 1.0)
    idx = np.where(bound <= alpha)[0]
    return None if len(idx) == 0 else float(np.asarray(lam_grid, float)[idx[0]])


def binomial_ucb(k, n, delta=0.10):
    """Exact (Clopper-Pearson) upper confidence bound for ``k`` violations in ``n`` trials."""
    if k >= n:
        return 1.0
    return float(_beta.ppf(1.0 - delta, k + 1, n - k))


def rcps(lam_grid, viol_counts, n, alpha, delta=0.10):
    """Risk-controlling prediction sets: first grid value whose upper bound is at most ``alpha``."""
    ub = np.array([binomial_ucb(int(k), int(n), delta) for k in viol_counts], float)
    idx = np.where(ub <= alpha)[0]
    return None if len(idx) == 0 else float(np.asarray(lam_grid, float)[idx[0]])


# ---------------------------------------------------------------- covariate-adjusted AROC (Janes and Pepe)
def aroc_stratified(y, s, strata):
    """AUROC computed within strata of a covariate and averaged with the case counts as weights."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, float)
    st = np.asarray(strata)
    num = 0.0
    den = 0.0
    for k in np.unique(st):
        m = st == k
        a = auroc(y[m], s[m])
        w = int(y[m].sum())
        if np.isfinite(a) and w > 0:
            num += w * a
            den += w
    return float(num / den) if den else float("nan")


def aroc_matched(case_scores, control_scores_by_case):
    """Mean placement value of each case among its matched controls (ties count one half)."""
    pv = []
    for sc, ctl in zip(case_scores, control_scores_by_case):
        c = np.asarray(ctl, float)
        if c.size == 0:
            continue
        pv.append(float((np.sum(sc > c) + 0.5 * np.sum(sc == c)) / c.size))
    return float(np.mean(pv)) if pv else float("nan")


# ---------------------------------------------------------------- deletion and addition identities
def m4_delta_dice_delete(T, P, G, t, p):
    """Exact change in volume Dice when a component is deleted.

    ``T`` true-positive, ``P`` predicted and ``G`` reference voxels; the component has ``p``
    voxels of which ``t`` are true.
    """
    return 2.0 * (T - t) / (P - p + G) - 2.0 * T / (P + G)


def m4_sign_rule(T, P, G, t, p):
    """Sign of ``Dice / 2 - purity``: +1 means that deleting the component raises Dice."""
    D = 2.0 * T / (P + G)
    q = (t / p) if p else float("inf")
    return float(np.sign(D / 2.0 - q))


def m4_add_raises_dice(T, P, G, q):
    """Adding a component of purity ``q`` raises Dice if and only if ``q > Dice / 2``."""
    return bool(q > (2.0 * T / (P + G)) / 2.0)


def select_components_under_budget(sizes, purities, budget_vox):
    """Take components in order of decreasing purity, skipping any that would exceed the budget.

    Returns the sorted indices kept and the number of voxels used.
    """
    order = np.argsort(-np.asarray(purities, float), kind="stable")
    kept = []
    used = 0.0
    for i in order:
        s = float(np.asarray(sizes, float)[i])
        if used + s > budget_vox:
            continue
        kept.append(int(i))
        used += s
    return sorted(kept), used


# ---------------------------------------------------------------- registration gate G1'
def g1_prime(Tg, C, F=None, cohort_best_is_applied=True, spacing=(1.0, 1.0, 1.0), cen_tol_mm=3.0,
             margin_tol=0.02, floor=0.85, dz_range=3):
    """Registration gate G1' for one subject.

    Parameters
    ----------
    Tg : array of bool, (z, x, y)
        The method's own reference mapped to canonical space by the applied transform
        (nearest neighbour).
    C : array of bool, (z, x, y)
        The canonical reference.
    F : array of bool, optional
        The method's field of view in canonical space (``None`` means everything).
    cohort_best_is_applied : bool
        Criterion (ii-a), computed over the cohort by the caller: the applied transform has the
        highest cohort-mean Dice among the alternatives.

    Criteria
    --------
    (i)     centroid of ``Tg & F`` within ``cen_tol_mm`` of the centroid of ``C & F``;
    (ii-a)  method level, see ``cohort_best_is_applied``;
    (ii-b)  subject level: none of the alternatives (8 in-plane orientations x axial offset in
            ``[-dz_range, dz_range]``, applied to ``Tg`` before the field-of-view restriction)
            beats the applied transform's ``Dice(Tg & F, C & F)`` by more than ``margin_tol``;
    (iii)   gross-error floor ``Dice(Tg & F, C & F) >= floor``.

    Label fidelity is reported (``dice_fov``, ``vol_ratio``) and not gated beyond the floor.
    Transposed orientations are generated only if the two in-plane axes have equal length.
    """
    Tg = np.asarray(Tg, bool)
    C = np.asarray(C, bool)
    F = np.ones_like(C) if F is None else np.asarray(F, bool)

    def overlap(a, b):
        s = int(a.sum()) + int(b.sum())
        return 2.0 * int((a & b).sum()) / s if s else float("nan")

    def cen(a):
        return (np.argwhere(a) * np.asarray(spacing, float)).mean(0) if a.any() else np.full(3, np.nan)

    def shift_z(V, dz):
        if dz == 0:
            return V
        out = np.zeros_like(V)
        if dz > 0:
            out[dz:] = V[:-dz]
        else:
            out[:dz] = V[-dz:]
        return out

    Cf, Tf = C & F, Tg & F
    res = {}
    for tr in (0, 1) if C.shape[1] == C.shape[2] else (0,):
        X = Tg.transpose(0, 2, 1) if tr else Tg
        for f1 in (0, 1):
            Y = X[:, ::-1, :] if f1 else X
            for f2 in (0, 1):
                Z = np.ascontiguousarray(Y[:, :, ::-1] if f2 else Y)
                for dz in range(-dz_range, dz_range + 1):
                    res[(tr, f1, f2, dz)] = overlap(shift_z(Z, dz) & F, Cf)
    applied = res[(0, 0, 0, 0)]
    oth = {k: v for k, v in res.items() if k != (0, 0, 0, 0)}
    best = max(oth, key=lambda k: -1.0 if oth[k] != oth[k] else oth[k])
    d = overlap(Tf, Cf)
    cd = float(np.linalg.norm(cen(Tf) - cen(Cf)))
    p_i = bool(cd <= cen_tol_mm)
    p_iib = bool(not (oth[best] > applied + margin_tol))
    p_iii = bool(d >= floor)
    return dict(passed=bool(p_i and p_iib and p_iii and cohort_best_is_applied), pass_i=p_i,
                pass_iia=bool(cohort_best_is_applied), pass_iib=p_iib, pass_iii=p_iii, dice_fov=d, cen_mm_fov=cd,
                best_alt=best, best_alt_dice=oth[best], margin=applied - oth[best],
                fov_tumour_frac=float(Cf.sum()) / max(int(C.sum()), 1),
                vol_ratio=float(Tf.sum()) / max(int(Cf.sum()), 1))
