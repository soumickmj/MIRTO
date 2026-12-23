#!/usr/bin/env python
"""The healthy training set as an analysis choice.

Score every training set separately (score_maps.py --maps maps_<set> --results <folder>) and run
multiverse_analysis.py in each folder; then pass the folders here, preferred set first (it is the
reference set and wins ties):

    training_data.py --data DIR --results DIR --sets IXI-HH+Guys=DIR1 MOOD+IXI=DIR2 ...

Computes, over all method x training-set combinations: the share of defensible universes whose
method order differs from the reference set, the variance shares with the training set as an
extra axis, and the stability of choosing a set per method on the validation subjects with six
rules (median slice Dice, pooled Dice, median volume Dice, mean volume Dice at 20 cm3, voxel
AUPRC, leave-one-subject-out mean volume Dice). The first three fit the threshold by pooled
validation Dice on 0.05 to 0.95 and are computed here on the common grid.

Output: training_reference_values.csv, training_order_change.csv, training_variance.csv,
training_selection.csv, training_joint_choices.csv.
"""

from pathlib import Path

import _common as C
from _common import mv, np, pd

RULES = ["median_slice_dice", "pooled_dice", "median_volume_dice", "mean_volume_dice_20cm3", "voxel_auprc",
         "tuned_leave_one_out"]
FIT_IDX = np.arange(10, 191, 2)  # thresholds 0.05, 0.06, ..., 0.95


def slice_counts(args, maps, method, ids):
    """Per validation subject: TP, predicted and reference voxels of every tumour slice."""
    args.maps = maps
    out = []
    for sid in ids:
        gt, brain = C.load_masks(args, "val", sid)
        amap, _ = C.load_map(args, "val", sid, method, gt.shape)
        m = C.normalise(amap, brain)
        z = [k for k in range(len(gt)) if gt[k].any()]
        tp = np.zeros((len(z), len(FIT_IDX)))
        pred = np.zeros_like(tp)
        for i, k in enumerate(z):
            values = np.sort(m[k][brain[k]])
            hits = np.sort(m[k][brain[k] & gt[k]])
            pred[i] = values.size - np.searchsorted(values, C.TAUS[FIT_IDX].astype(np.float32))
            tp[i] = hits.size - np.searchsorted(hits, C.TAUS[FIT_IDX].astype(np.float32))
        out.append((tp, pred, np.array([gt[k].sum() for k in z], float)))
    return out


class Cell:
    """Validation quantities of one method trained on one set."""

    def __init__(self, scores, slices, vox):
        v = scores
        self.tp, self.pv = v["tp"][0, 0, 0].astype(float), v["pv"][0, 0].astype(float)
        self.gt = v["gt"][0, 0].astype(float)
        self.hits, self.nles = v["hits"][0, 0, 0, 0, 0].astype(float), v["nles"][0, 0].astype(float)
        self.ap = v["ap"][0, 0]
        self.slices = slices
        self.vox = vox
        # volume counts over all slices at the thresholds of the legacy rules
        self.stp, self.spv, self.sgt = self.tp[:, FIT_IDX], self.pv[:, FIT_IDX], self.gt

    def select(self, idx):
        return C.select_val(self.tp[idx], self.pv[idx], self.gt[idx], self.hits[idx], self.nles[idx], self.vox, 20)

    def scores(self, idx):
        tp, pv, gt = self.stp[idx].sum(0), self.spv[idx].sum(0), self.sgt[idx].sum()
        pooled = 2 * tp / np.maximum(pv + gt, 1)
        j = int(np.argmax(pooled))
        sd = np.concatenate([2 * s[0][:, j] / np.maximum(s[1][:, j] + s[2], 1)
                             for s in (self.slices[i] for i in idx)])
        vd = 2 * self.stp[idx, j] / np.maximum(self.spv[idx, j] + self.sgt[idx], 1)
        k = self.select(idx)
        dice20 = np.nan if k is None else np.mean(2 * self.tp[idx, k] / (self.pv[idx, k] + self.gt[idx]))
        total = 0.0
        unique, count = np.unique(idx, return_counts=True)
        for i, c in zip(unique, count):
            kk = self.select(idx[idx != i])
            total += np.nan if kk is None else c * 2 * self.tp[i, kk] / (self.pv[i, kk] + self.gt[i])
        return [np.median(sd), pooled[j], np.median(vd), dice20, np.nanmean(self.ap[idx]), total / len(idx)]


def choose(values):
    """Index of the best set; ties go to the set listed first; -1 if none is defined."""
    if not np.isfinite(values).any():
        return -1
    return int(np.flatnonzero(values >= np.nanmax(values) - 1e-12)[0])


def parse_set(text):
    name, folder = text.split("=", 1)
    return name, Path(folder)


def main(argv=None):
    p = C.parser(__doc__, data=True)
    p.add_argument("--sets", nargs="+", type=parse_set, default=None, metavar="NAME=FOLDER")
    p.add_argument("--n-boot", type=int, default=10000, help="resamples of the validation subjects")
    p.add_argument("--n-boot-test", type=int, default=1000, help="resamples of the test subjects")
    args = C.parse(p, argv)
    if not args.sets:
        p.error("--sets is required")
    names = [n for n, _ in args.sets]
    universes = {n: dict(np.load(f / "multiverse_universes.npz")) for n, f in args.sets}
    first = universes[names[0]]
    methods = [m for m in first["methods"].tolist() if m not in C.BASELINES]
    axes = first["axes"].tolist()
    levels = [x.split("|") for x in first["levels"].tolist()]

    def defensible(name):
        u = universes[name]
        sel = [u["methods"].tolist().index(m) for m in methods]
        return np.moveaxis(u["values"][sel][:, 0, :, 0, :3], 0, -1)

    stack = np.stack([defensible(n) for n in names])
    ref_ix = mv.universe_index(axes, levels, dict(
        reference="C", support="full", volume="true", threshold="val24", burden="20", postproc="global",
        lesion_def="6conn_floor", hit="iou10", aggregation="mean", metric="dice"))
    test_ref = np.array([[universes[n]["values"][(universes[n]["methods"].tolist().index(m),) + ref_ix]
                          for n in names] for m in methods])
    C.write([dict(training_set=n, method=m, dice_20cm3=test_ref[i, j])
             for i, m in enumerate(methods) for j, n in enumerate(names)],
            args.results / "training_reference_values.csv")
    metric_axis = stack.ndim - 3  # position of the metric axis within one set (method axis last)
    change = []
    for j, name in enumerate(names[1:], 1):
        differs = (np.argsort(-stack[j], -1) != np.argsort(-stack[0], -1)).any(-1)
        change.append(dict(training_set=name, metric="all", share_order_changed=differs.mean()))
        for k, metric in enumerate(C.METRICS):
            change.append(dict(training_set=name, metric=metric,
                               share_order_changed=np.take(differs, k, axis=metric_axis).mean()))
    C.write(change, args.results / "training_order_change.csv")
    variance = []
    names_d = ["training_set"] + [a for a in axes if a not in ("reference", "volume")]
    blocks = [("all", stack, names_d)] + [(m, stack[..., k, :], names_d[:-1]) for k, m in enumerate(C.METRICS)]
    for tag, block, ax in blocks:
        if not np.isfinite(block).all():
            continue
        h = mv.variance_shares(block, ax)
        main_share, interaction = h["per_axis"].get("training_set", (np.nan, np.nan))
        variance.append(dict(metric=tag, method_share=h["method_share"], axis_share=h["axis_share"],
                             training_set_main=main_share, method_x_training_set=interaction))
    C.write(variance, args.results / "training_variance.csv")

    ids = C.subjects(args, "val")
    cells = [[Cell(C.load_scores(f / "scores", "val", m), slice_counts(args, f"maps_{n}", m, ids), args.voxel_mm3)
              for n, f in args.sets] for m in methods]

    def all_scores(idx):
        return np.array([[c.scores(idx) for c in row] for row in cells])  # [method, set, rule]

    point = all_scores(np.arange(len(ids)))
    boot = np.array([all_scores(i) for i in mv.subject_resamples(len(ids), args.n_boot, 20260928)])
    rows, joint = [], []
    for r, rule in enumerate(RULES):
        picks = np.array([[choose(b[i, :, r]) for i in range(len(methods))] for b in boot])
        for i, method in enumerate(methods):
            chosen = choose(point[i, :, r])
            regret = np.array([test_ref[i].max() - test_ref[i, k] if k >= 0 else np.nan for k in picks[:, i]])
            lo, hi = np.nanpercentile(regret, [2.5, 97.5])
            for j, name in enumerate(names):
                values = boot[:, i, j, r]
                vlo, vhi = np.nanpercentile(values, [2.5, 97.5])
                rows.append(dict(rule=rule, method=method, training_set=name, val_score=point[i, j, r], val_lo=vlo,
                                 val_hi=vhi, chosen=j == chosen, selection_frequency=(picks[:, i] == j).mean(),
                                 test_dice=test_ref[i, j], test_regret=test_ref[i].max() - test_ref[i, j],
                                 point_choice_frequency=(picks[:, i] == chosen).mean(),
                                 mean_regret_over_resamples=np.nanmean(regret), regret_lo=lo, regret_hi=hi))
        sets, count = np.unique(picks, axis=0, return_counts=True)
        for row, n in sorted(zip(sets, count), key=lambda z: -z[1]):
            joint.append(dict(rule=rule, **{m: names[k] if k >= 0 else "none" for m, k in zip(methods, row)},
                              frequency=n / args.n_boot, distinct_choices=len(sets)))
    C.write(rows, args.results / "training_selection.csv")
    C.write(joint, args.results / "training_joint_choices.csv")

    # variance shares with intervals from resamples of the test subjects
    from multiverse_analysis import Study

    studies = []
    for _, folder in args.sets:
        sub = C.parser("", scores=True).parse_args(["--results", str(folder)])
        sub.scores, sub.methods = folder / "scores", methods
        sub.voxel_mm3, sub.declared = args.voxel_mm3, []
        studies.append(Study(sub, methods))
    replicates = []
    for idx in mv.subject_resamples(studies[0].n, args.n_boot_test, C.SEED):
        block = np.stack([s.defensible(s.values(idx))[0] for s in studies])
        if np.isfinite(block).all():
            replicates.append(mv.variance_shares(block, names_d))
    if replicates:
        table = pd.DataFrame(variance).set_index("metric")
        for key, f in (("method_share", lambda h: h["method_share"]),
                       ("method_x_training_set", lambda h: h["per_axis"]["training_set"][1])):
            lo, hi = mv.percentile_interval([f(h) for h in replicates])
            table.loc["all", f"{key}_lo"], table.loc["all", f"{key}_hi"] = lo, hi
        C.write(table.reset_index().to_dict("records"), args.results / "training_variance.csv")


if __name__ == "__main__":
    main()
