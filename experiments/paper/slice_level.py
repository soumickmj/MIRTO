#!/usr/bin/env python
"""Slice-level detection with anatomy control (H9): marginal AUROC, area-quintile-stratified,
matched pairs (calipers 0.2, 0.1, 0.05 SD), matched on area and position, spline regression of
negative slices (df 5 and 8), two covariate-only scorers, the within-subject permutation null and
the borrowed-map null (50 subjects nearest in mean brain area).

Input: score arrays. Output: slice_level.csv.
"""

import zlib

import _common as C
from _common import ev, mv, np, pd
from scipy.interpolate import BSpline

CALIPERS = (0.2, 0.1, 0.05)
PRIMARY = "matched_area_0.2"
N_PERM, N_DONOR = 20, 50


def spline_basis(x, df, k=3):
    lo, hi = x.min(), x.max()
    if hi <= lo:
        return np.zeros((x.size, 0))
    inner = np.quantile(x, np.linspace(0, 1, df - k + 2)[1:-1])
    knots = np.r_[[lo] * (k + 1), inner, [hi] * (k + 1)]
    return BSpline.design_matrix(np.clip(x, lo, hi), knots, k).toarray()[:, 1:]


def regression_aroc(score, bs, df):
    """Placement of each positive slice among the residuals of a fit on the negative slices."""
    ok = ~np.isnan(score)
    score, y = score[ok], bs["y"][ok]
    neg = ~y
    if neg.sum() < 15 or y.sum() == 0:
        return np.nan
    x = np.column_stack([np.ones(y.size), spline_basis(bs["area"][ok], df), spline_basis(bs["rel"][ok], df)])
    beta, *_ = np.linalg.lstsq(x[neg], score[neg], rcond=None)
    r = score - x @ beta
    r = np.round(r / max(np.std(r[neg]), 1e-12), 9)
    return ev.aroc_matched(r[y], [r[neg]] * int(y.sum()))


def estimators(score, bs, regression=True):
    y = bs["y"]
    ok = ~np.isnan(score)
    out = {"marginal": ev.auroc(y[ok], score[ok])}
    num = den = 0.0
    for level in np.unique(bs["q"]):
        m = (bs["q"] == level) & ok
        if y[m].sum() and (~y[m]).sum():
            w = float(y[m].sum() * (~y[m]).sum())
            num += w * ev.auroc(y[m], score[m])
            den += w
    out["stratified"] = num / den if den else np.nan
    for name, (partner, distance) in bs["match"].items():
        for caliper in CALIPERS if name == "area" else CALIPERS[:1]:
            keep = distance <= caliper
            a, b = score[bs["pos"][keep]], score[partner[keep]]
            good = ~(np.isnan(a) | np.isnan(b))
            a, b = a[good], b[good]
            out[f"matched_{name}_{caliper}"] = float(((a > b) + 0.5 * (a == b)).mean()) if a.size else np.nan
    for name, (_, distance) in bs["match"].items():
        for caliper in CALIPERS if name == "area" else CALIPERS[:1]:
            out[f"matched_fraction_{name}_{caliper}"] = float((distance <= caliper).mean())
    if regression:
        for df in (5, 8):
            out[f"regression_df{df}"] = regression_aroc(score, bs, df)
    return out


def covariates(z, i):
    """Slice covariates and matched negative slices of one subject (full support, reference C)."""
    sel = np.flatnonzero((z["sl_support"] == 0) & (z["sl_subject"] == i))
    y = z["sl_gt"][0][sel].astype(bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return None
    area, rel = z["sl_brain"][sel].astype(float), z["sl_rel"][sel].astype(float)
    sa, sr = area.std() or 1.0, rel.std() or 1.0
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    d_area = np.abs(area[pos, None] - area[None, neg]) / sa
    d_both = np.sqrt(d_area**2 + ((rel[pos, None] - rel[None, neg]) / sr) ** 2)
    match = {}
    for name, d in (("area", d_area), ("areapos", d_both)):
        j = d.argmin(1)
        match[name] = (neg[j], d[np.arange(len(pos)), j])
    q = pd.qcut(area, 5, labels=False, duplicates="drop")
    return dict(sel=sel, y=y, q=q, area=area, rel=rel, pos=pos, match=match)


def nanmean(values):
    x = np.array(values, float)
    return float(np.nanmean(x)) if np.isfinite(x).any() else np.nan


def main(argv=None):
    p = C.parser(__doc__, scores=True)
    p.add_argument("--n-boot", type=int, default=10000)
    args = C.parse(p, argv)
    methods = C.score_methods(args, baselines=True)
    scores = {m: C.load_scores(args.scores, "test", m, args.exclude) for m in methods}
    first = scores[methods[0]]
    base = {i: covariates(first, i) for i in range(len(first["subjects"]))}
    ids = [i for i, b in base.items() if b is not None]
    base = [base[i] for i in ids]
    mean_area = np.array([b["area"].mean() for b in base])
    donors = [[j for j in np.argsort(np.abs(mean_area - a), kind="stable") if j != i][:N_DONOR]
              for i, a in enumerate(mean_area)]
    table = {"control: brain area": [estimators(b["area"], b) for b in base],
             "control: mid-brain closeness": [estimators(-np.abs(b["rel"] - 0.5), b) for b in base]}
    nulls = {}
    for method in methods:
        z = scores[method]
        sc = [z["sl_score"][b["sel"]].astype(float) for b in base]
        table[method] = [estimators(s, b) for s, b in zip(sc, base)]
        perm, borrowed = [], []
        for i, (s, b) in enumerate(zip(sc, base)):
            sid = first["subjects"][ids[i]]
            draws = [estimators(np.random.default_rng(zlib.crc32(f"{method}|{sid}|{d}".encode())).permutation(s), b,
                                regression=False) for d in range(N_PERM)]
            perm.append({k: nanmean([x[k] for x in draws]) for k in draws[0]})
            draws = []
            for u in donors[i]:
                t = np.full(len(s), np.nan)
                k = min(len(s), len(sc[u]))
                t[:k] = sc[u][:k]
                draws.append(estimators(t, b, regression=False))
            borrowed.append({k: nanmean([x[k] for x in draws]) for k in draws[0]} if draws else {})
        nulls[method] = dict(permutation=perm, borrowed=borrowed)
    idx = mv.subject_resamples(len(base), args.n_boot, C.SEED)
    rows = []

    def add(scorer, quantity, x):
        for how in ("mean", "median"):
            rows.append(dict(scorer=scorer, quantity=quantity, aggregation=how, **C.boot_summary(x, idx, how)))

    for scorer, values in table.items():
        for key in values[0]:
            add(scorer, key, [v[key] for v in values])
        if scorer in nulls:
            for name, null in nulls[scorer].items():
                if null and PRIMARY in null[0]:
                    add(scorer, f"{name}_null", [n[PRIMARY] for n in null])
                    add(scorer, f"observed_minus_{name}", [v[PRIMARY] - n[PRIMARY] for v, n in zip(values, null)])
    C.write(rows, args.results / "slice_level.csv")


if __name__ == "__main__":
    main()
