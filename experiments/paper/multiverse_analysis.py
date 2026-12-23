#!/usr/bin/env python
"""Multiverse of evaluation choices: universe values, flip shares (H1), variance shares (H2),
shares within each metric and Kendall tau-b against the reference universe, with a paired
subject bootstrap. Test-matched and per-subject thresholds are re-selected in every replicate;
validation and conformal thresholds stay fixed.

Input: score arrays from score_maps.py. Output: multiverse_summary.csv,
multiverse_universes.npz, within_metric.csv, universe_scores.csv, orders.csv,
baseline_outranking.csv.
"""

import _common as C
from _common import ev, mv, np
from score_maps import stratified

AXES = ["reference", "support", "volume", "threshold", "burden", "postproc",
        "lesion_def", "hit", "aggregation", "metric"]
TF = [C.METRICS.index(m) for m in ("auroc_vox", "auprc_vox", "slice_auroc_marg", "slice_auroc_adj")]
DI, SI = C.METRICS.index("dice"), C.METRICS.index("lesion_sens")


def auc_hist(hp, hn):
    n_pos, n_neg = float(hp.sum()), float(hn.sum())
    if n_pos == 0 or n_neg == 0:
        return np.nan
    below = np.cumsum(hn) - hn
    return float((hp * (below + 0.5 * hn)).sum() / (n_pos * n_neg))


def ap_hist(hp, hn):
    tp, fp = np.cumsum(hp[::-1]).astype(float), np.cumsum(hn[::-1]).astype(float)
    if hp.sum() == 0:
        return np.nan
    rec = tp / float(hp.sum())
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1.0), 0.0)
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def aggregate(num, den, how):
    """Per-subject ratio num/den by mean or median, or pooled as sum(num)/sum(den)."""
    if how == "pooled":
        s = den.sum(-1)
        return np.where(s > 0, num.sum(-1) / np.where(s > 0, s, 1), np.nan)
    with np.errstate(all="ignore"):
        x = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
        return (np.nanmean if how == "mean" else np.nanmedian)(x, -1)


class Study:
    """All score arrays of one comparison and the universe values computed from them."""

    def __init__(self, args, methods):
        self.methods = methods
        self._rows = {}
        self.test = [C.load_scores(args.scores, "test", m, args.exclude) for m in methods]
        self.val = [C.load_scores(args.scores, "val", m, args.exclude) for m in methods]
        self.n = len(self.test[0]["subjects"])
        for z in self.test[1:]:
            if list(z["subjects"]) != list(self.test[0]["subjects"]):
                raise SystemExit("methods were scored on different test subjects")
        models = [i for i, m in enumerate(methods) if m not in C.BASELINES]
        self.refs = [r for r in ("C", "B", "RT") if all(r in self.test[i]["refs"] for i in models)]
        self.vox = args.voxel_mm3
        self.declared = dict(args.declared)
        self.volumes = ["true", "declared"] if self.declared else ["true"]
        self.levels = [self.refs, C.SUPPORTS, self.volumes, C.PROTOCOLS, C.BUDGETS, C.ARMS, C.LDEFS,
                       C.CRITS, C.AGGS, C.METRICS]
        self.shape = tuple(len(x) for x in self.levels)

    def rows(self, s, u):
        """Slice rows of every subject for one method and support (cached)."""
        if (s, u) in self._rows:
            return self._rows[s, u]
        z = self.test[s]
        sel = np.flatnonzero(z["sl_support"] == u)
        order = sel[np.argsort(z["sl_subject"][sel], kind="stable")]
        cuts = np.searchsorted(z["sl_subject"][order], np.arange(self.n + 1))
        self._rows[s, u] = [order[cuts[i]:cuts[i + 1]] for i in range(self.n)]
        return self._rows[s, u]

    def values(self, idx=None):
        idx = np.arange(self.n) if idx is None else idx
        out = np.full((len(self.methods),) + self.shape, np.nan)
        for s, method in enumerate(self.methods):
            t, v = self.test[s], self.val[s]
            for r, ref in enumerate(self.refs):
                if ref not in t["refs"]:
                    continue
                ri = list(t["refs"]).index(ref)
                for u in range(len(C.SUPPORTS)):
                    self._threshold_free(out[s, r, u], s, ri, u, idx)
                    for vi, vol in enumerate(self.volumes):
                        vox = self.vox if vol == "true" else self.declared.get(method, self.vox)
                        self._thresholded(out[s, r, u, vi], t, v, ri, u, vox, idx)
        return out

    def _threshold_free(self, block, s, r, u, idx):
        t = self.test[s]
        au, ap, slm, sla = (t[k][r, u][idx] for k in ("au", "ap", "slm", "sla"))
        hp, hn = t["hp"][r, u][idx].sum(0), t["hn"][r, u][idx].sum(0)
        rows = self.rows(s, u)
        pooled = np.concatenate([rows[i] for i in idx])
        pm = pa = np.nan
        if len(pooled):
            y, score = t["sl_gt"][r][pooled].astype(bool), t["sl_score"][pooled]
            pm, pa = ev.auroc(y, score), stratified(y, score, t["sl_brain"][pooled])
        with np.errstate(all="ignore"):
            table = {"mean": [np.nanmean(x) for x in (au, ap, slm, sla)],
                     "median": [np.nanmedian(x) for x in (au, ap, slm, sla)],
                     "pooled": [auc_hist(hp, hn), ap_hist(hp, hn), pm, pa]}
        for g, how in enumerate(C.AGGS):
            for metric, value in zip(TF, table[how]):
                block[..., g, metric] = value

    def _thresholded(self, block, t, v, r, u, vox, idx):
        gt = t["gt"][r, u][idx].astype(float)
        nles = t["nles"][r][:, idx].astype(float)
        for a in range(len(C.ARMS)):
            tp, pv = t["tp"][r, u, a][idx].astype(float), t["pv"][u, a][idx].astype(float)
            hits = t["hits"][r, u, a][:, :, idx].astype(float)
            vtp, vpv = v["tp"][r, u, a].astype(float), v["pv"][u, a].astype(float)
            vgt = v["gt"][r, u].astype(float)
            guard, n_guard = v["hits"][r, u, a, 0, 0].astype(float), v["nles"][r, 0].astype(float)
            for bi, b in enumerate(C.BUDGETS):
                chosen = [C.select_val(vtp, vpv, vgt, guard, n_guard, vox, b),
                          C.select_conformal(vtp, vpv, vox, b), C.select_matched(tp, pv, vox, b),
                          C.FIXED_IDX, C.select_oracle(tp, pv, gt, vox, b)]
                for pi, k in enumerate(chosen):
                    if k is None:
                        continue
                    tp_k, pv_k, hits_k = C.take(tp, k), C.take(pv, k), C.take(hits, k)
                    for g, how in enumerate(C.AGGS):
                        block[pi, bi, a, :, :, g, DI] = aggregate(2 * tp_k, pv_k + gt, how)
                        num, den = np.broadcast_arrays(hits_k, nles[:, None, :])
                        block[pi, bi, a, :, :, g, SI] = aggregate(num, den, how)

    def reference_choice(self):
        return mv.universe_index(AXES, self.levels, dict(
            reference="C", support="full", volume="true", threshold="val24", burden=20, postproc="global",
            lesion_def="6conn_floor", hit="iou10", aggregation="mean", metric="dice"))

    def defensible(self, values):
        """Model values on the defensible set, (universe axes without reference and volume, method)."""
        models = [i for i, m in enumerate(self.methods) if m not in C.BASELINES]
        block = values[models][:, 0, :, 0, :3]
        return np.moveaxis(block, 0, -1), [self.methods[i] for i in models]

    def statistics(self, values):
        y, models = self.defensible(values)
        names = [a for a in AXES if a not in ("reference", "volume")]
        out = {}
        everything = np.moveaxis(values[[self.methods.index(m) for m in models]], 0, -1)
        for tag, block in (("defensible", y), ("all", everything)):
            shares, top = mv.flip_shares(block, models)
            out[tag, "largest_flip_share", ""] = top
            for (a, b), share in shares.items():
                out[tag, "flip_share", f"{a} vs {b}"] = share
        for tag, block, axes in (("defensible", y, names), ("all", everything, AXES)):
            # infeasible thresholds leave cells empty; the decomposition needs a complete factorial
            out[tag, "nonfinite_cells", ""] = int((~np.isfinite(block)).sum())
            if np.isfinite(block).all():
                h = mv.variance_shares(block, axes)
                for key in ("method_share", "axis_share", "remainder_share"):
                    out[tag, key, ""] = h[key]
                for axis, (main_share, inter) in h["per_axis"].items():
                    out[tag, "axis_main", axis] = main_share
                    out[tag, "axis_x_method", axis] = inter
        for m, metric in enumerate(C.METRICS):
            block = y[..., m, :]
            if np.isfinite(block).all():
                h = mv.variance_shares(block, names[:-1])
                shares, top = mv.flip_shares(block, models)
                out[metric, "method_share", ""] = h["method_share"]
                out[metric, "axis_share", ""] = h["axis_share"]
                out[metric, "largest_flip_share", ""] = top
                for (a, b), share in shares.items():
                    out[metric, "flip_share", f"{a} vs {b}"] = share
        reference = values[(slice(None),) + self.reference_choice()]
        reference = reference[[self.methods.index(m) for m in models]]
        flat = y.reshape(-1, len(models))
        tau = mv.kendall_tau_b(flat[np.isfinite(flat).all(1)], reference)
        out["defensible", "kendall_mean", ""] = float(np.nanmean(tau))
        out["defensible", "kendall_median", ""] = float(np.nanmedian(tau))
        out["defensible", "kendall_share_identical", ""] = float(np.nanmean(tau > 1 - 1e-12))
        return out


def declared_volume(text):
    method, value = text.split("=")
    return method, float(value)


def main(argv=None):
    p = C.parser(__doc__, scores=True)
    p.add_argument("--voxel-mm3", type=float, default=1.0)
    p.add_argument("--declared", nargs="*", default=[], type=declared_volume, metavar="METHOD=MM3",
                   help="voxel volume declared by a method's own pipeline (adds the volume level 'declared')")
    p.add_argument("--n-boot", type=int, default=1000)
    args = C.parse(p, argv)
    methods = C.score_methods(args, baselines=True)
    study = Study(args, methods)
    values = study.values()
    np.savez_compressed(args.results / "multiverse_universes.npz", values=values, methods=np.array(methods),
                        axes=np.array(AXES), levels=np.array(["|".join(map(str, x)) for x in study.levels]))
    point = study.statistics(values)
    replicates = [study.statistics(study.values(i)) for i in mv.subject_resamples(study.n, args.n_boot, C.SEED)]
    rows = []
    for key, value in point.items():
        lo, hi = mv.percentile_interval([r.get(key, np.nan) for r in replicates]) if replicates else (np.nan,) * 2
        rows.append(dict(set=key[0], quantity=key[1], item=key[2], estimate=value, lo=lo, hi=hi))
    C.write(rows, args.results / "multiverse_summary.csv")
    C.write([r for r in rows if r["set"] in C.METRICS], args.results / "within_metric.csv")
    y, models = study.defensible(values)
    spread, orders = [], []
    for k, metric in enumerate(C.METRICS):
        block = y[..., k, :].reshape(-1, len(models))
        block = block[np.isfinite(block).all(1)]
        if not len(block):
            continue
        for j, model in enumerate(models):
            q1, q2, q3 = np.percentile(block[:, j], [25, 50, 75])
            spread.append(dict(metric=metric, model=model, universes=len(block), median=q2, q25=q1, q75=q3,
                               share_ranked_first=float((block.argmax(1) == j).mean())))
        ranks, count = np.unique(np.argsort(-block, 1, kind="stable"), axis=0, return_counts=True)
        for row, n in zip(ranks, count):
            orders.append(dict(metric=metric, order=" > ".join(models[i] for i in row), share=n / len(block),
                               distinct_orders=len(ranks)))
    C.write(spread, args.results / "universe_scores.csv")
    C.write(orders, args.results / "orders.csv")
    out = []
    ref_c = np.moveaxis(values[:, 0], 0, -1).reshape(-1, len(methods))
    defensible = np.moveaxis(values[:, 0, :, 0, :3], 0, -1).reshape(-1, len(methods))
    for tag, block in (("defensible", defensible), ("reference C, all", ref_c)):
        for i, base in enumerate(methods):
            for j, model in enumerate(methods):
                if base in C.BASELINES and model not in C.BASELINES:
                    ok = np.isfinite(block[:, [i, j]]).all(1)
                    d = block[ok, i] - block[ok, j]
                    out.append(dict(set=tag, baseline=base, model=model, n=int(ok.sum()),
                                    share_baseline_higher=float((d > mv.TIE).mean()),
                                    share_tied=float((np.abs(d) <= mv.TIE).mean())))
    C.write(out, args.results / "baseline_outranking.csv")


if __name__ == "__main__":
    main()
