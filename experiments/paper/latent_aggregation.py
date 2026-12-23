#!/usr/bin/env python
"""Training-free aggregation of REFLECT's latent channels (exploratory).

Step 1, "build": write one map per rule on the common grid to <subject>/maps_latent/, from
<subject>/reflect_residuals.npz with
    image_residual   (S, H, W) or (S, C, H, W), input minus reconstruction on the method grid;
    latent_residual  (S, 4, h, w), corrected minus encoded latent;
    published_map    (S, H, W), optional: REFLECT's own map (otherwise the mean rule is used).
Then score them: score_maps.py --maps maps_latent --results <latent results>.

Step 2, "evaluate": compare the rules with the published map at its validation threshold, at
matched realised burden (cohort and per subject), with and without hysteresis, and apply the
retention criterion for the MAD rule.

Output of "evaluate": latent_at_val_threshold.csv, latent_matched.csv, latent_mad_criterion.csv.
"""

from types import SimpleNamespace

import _common as C
from _common import mv, ndi, np, pd

from mirto.core.geometry import crop_to_brain, to_common_grid

SIGMA_LATENT, SIGMA_IMAGE, CLIP, SCALE, VOXEL_REFLECT = 1.0, 3.0, 0.4, 2.5, 0.8786
FAMILY = ["published", "latent_mean", "latent_mad", "latent_l2", "latent_q99", "latent_whitened"]
CONTROLS = ["image_only", "latent_only", "no_clipping", "smooth_1mm"]
OFF, MAD = "published", "latent_mad"
GRID = np.arange(10, 191, 2)  # thresholds 0.05, 0.06, ..., 0.95


def norm01(a):
    m = float(np.nanmax(a))
    return a / m if m > 0 else a


def build_rules(z, brain):
    """All maps on the method grid. ``brain`` is the slice mask on the same grid."""
    image = np.abs(np.asarray(z["image_residual"], np.float32))
    if image.ndim == 4:
        image = image.max(axis=1)
    latent = ndi.gaussian_filter(np.abs(np.asarray(z["latent_residual"], np.float32)),
                                 sigma=(0, 0, SIGMA_LATENT, SIGMA_LATENT), mode="nearest")

    def smooth(a, sigma):
        return ndi.gaussian_filter(a, sigma=(0, sigma, sigma), mode="nearest") if sigma > 0 else a

    def image_stream(sigma=SIGMA_IMAGE, upper=None):
        a = np.minimum(image, CLIP) * SCALE if upper is None else np.minimum(image, upper)
        return norm01(smooth(a, sigma))

    def up(a):
        if a.shape == image.shape:
            return norm01(a)
        return norm01(ndi.zoom(a, [s / t for s, t in zip(image.shape, a.shape)], order=0, mode="nearest"))

    median = np.median(latent, axis=1, keepdims=True)
    centre = np.median(latent, axis=(0, 2, 3), keepdims=True)
    spread = np.median(np.abs(latent - centre), axis=(0, 2, 3), keepdims=True)
    streams = {"latent_mean": latent.mean(axis=1), "latent_mad": np.median(np.abs(latent - median), axis=1),
               "latent_l2": np.sqrt((latent**2).sum(axis=1)), "latent_q99": np.quantile(latent, 0.99, axis=1),
               "latent_whitened": ((latent - centre) / (1.4826 * spread + 1e-8)).mean(axis=1)}
    img, lat = image_stream(), up(streams["latent_mean"])
    out = {name: norm01(0.5 * img + 0.5 * up(np.maximum(a, 0))) for name, a in streams.items()}
    out["published"] = norm01(np.asarray(z["published_map"], np.float32)) if "published_map" in z else out["latent_mean"]
    upper = float(np.quantile(image[brain], 0.995)) if brain.any() else CLIP
    out["image_only"], out["latent_only"] = img, lat
    out["no_clipping"] = norm01(0.5 * image_stream(upper=upper) + 0.5 * lat)
    out["smooth_1mm"] = norm01(0.5 * image_stream(sigma=1.0 / VOXEL_REFLECT ** (1 / 3)) + 0.5 * lat)
    return out


def build(args):
    import nibabel as nib

    for split in ("val", "test"):
        for sid in C.subjects(args, split):
            folder = args.data / split / sid
            image = nib.load(folder / "brain.nii.gz")
            brain = np.asanyarray(image.dataobj) > 0
            z0, z1 = crop_to_brain(brain)
            with np.load(folder / "reflect_residuals.npz") as z:
                residual = np.asarray(z["image_residual"])
                mask = np.abs(residual) > 0
                mask = mask.any(axis=1) if mask.ndim == 4 else mask
                rules = build_rules(z, mask)
            (folder / "maps_latent").mkdir(exist_ok=True)
            for name, amap in rules.items():
                bank = SimpleNamespace(maps=amap, brain=mask, slice_ids=None)
                common, _ = to_common_grid("reflect", bank, brain[:, :, z0:z1], z0)
                nib.save(nib.Nifti1Image(common, image.affine), folder / "maps_latent" / f"{name}.nii.gz")
        print(f"built {split}")


def interpolate_per_subject(fp, dice, target, near):
    """Dice of each subject at its target FP volume, interpolated on the subject's own curve."""
    a, c = fp[:, :-1], fp[:, 1:]
    bracket = (np.minimum(a, c) <= target[:, None] + 1e-12) & (target[:, None] <= np.maximum(a, c) + 1e-12)
    steps = np.arange(bracket.shape[1])
    k = np.argmin(np.where(bracket, np.abs(steps + 0.5 - near) - 1e-9 * steps, np.inf), 1)
    j = np.arange(len(fp))
    fa, fc, da, dc = a[j, k], c[j, k], dice[j, k], dice[j, k + 1]
    w = np.where(np.abs(fc - fa) > 0, (target - fa) / np.where(np.abs(fc - fa) > 0, fc - fa, 1), 0.0)
    return np.where(bracket.any(1), da + w * (dc - da), np.nan)


def evaluate(args):
    test = {r: C.load_scores(args.scores, "test", r, args.exclude) for r in FAMILY + CONTROLS}
    val = {r: C.load_scores(args.scores, "val", r, args.exclude) for r in FAMILY + CONTROLS}
    idx = mv.subject_resamples(len(test[OFF]["subjects"]), args.n_boot, C.SEED)
    at_val, matched = [], []
    for growth, arm in enumerate((0, 1)):
        curves = {}
        for rule, t in test.items():
            tp, pv = t["tp"][0, 0, arm][:, GRID].astype(float), t["pv"][0, arm][:, GRID].astype(float)
            curves[rule] = (C.fp_cm3(pv, tp, args.voxel_mm3), C.dice_curve(tp, pv, t["gt"][0, 0].astype(float)))
        for budget in C.BUDGETS:
            chosen = {}
            for rule, v in val.items():
                k = C.select_val(v["tp"][0, 0, arm][:, GRID].astype(float), v["pv"][0, arm][:, GRID].astype(float),
                                 v["gt"][0, 0].astype(float), v["hits"][0, 0, arm, 0, 0][:, GRID].astype(float),
                                 v["nles"][0, 0].astype(float), args.voxel_mm3, budget)
                if k is None:
                    continue
                chosen[rule] = k
                fp, dice = curves[rule]
                for how in ("mean", "median"):
                    at_val.append(dict(rule=rule, growth=growth, budget=budget, aggregation=how,
                                       tau=C.TAUS[GRID][k], fp_cm3=fp[:, k].mean(),
                                       **C.boot_summary(dice[:, k], idx, how)))
            if OFF not in chosen:
                continue
            ref_fp, ref_dice = (x[:, chosen[OFF]] for x in curves[OFF])
            for rule, (fp, dice) in curves.items():
                k = int(np.argmin(np.abs(fp.mean(0) - ref_fp.mean()) - 1e-12 * np.arange(len(GRID))))
                by_subject = interpolate_per_subject(fp, dice, ref_fp, k)
                for matching, x in (("cohort", dice[:, k]), ("subject", by_subject)):
                    for how in ("mean", "median"):
                        matched.append(dict(matching=matching, rule=rule, growth=growth, budget=budget,
                                            aggregation=how, target_fp=ref_fp.mean(), n=int(np.isfinite(x).sum()),
                                            **C.boot_summary(x - ref_dice, idx, how)))
    criterion = []
    table = pd.DataFrame(matched)
    for key, g in table[table.aggregation == "mean"].groupby(["matching", "growth", "budget"]):
        family = g[g.rule.isin(FAMILY)].set_index("rule")
        others = family.drop(MAD)
        best = others.estimate.idxmax()
        m, o = family.loc[MAD], others.loc[best]
        separate = bool(m.lo > o.hi or o.lo > m.hi)
        criterion.append(dict(matching=key[0], growth=key[1], budget=key[2], mad_minus_published=m.estimate,
                              mad_lo=m.lo, mad_hi=m.hi, best_other=best, best_other_minus_published=o.estimate,
                              best_lo=o.lo, best_hi=o.hi,
                              mad_retained=bool(separate and m.estimate > o.estimate)))
    C.write(at_val, args.results / "latent_at_val_threshold.csv")
    C.write(matched, args.results / "latent_matched.csv")
    C.write(criterion, args.results / "latent_mad_criterion.csv")


def main(argv=None):
    p = C.parser(__doc__, data=True, scores=True)
    p.add_argument("step", choices=["build", "evaluate"])
    p.add_argument("--n-boot", type=int, default=10000)
    args = C.parse(p, argv)
    {"build": build, "evaluate": evaluate}[args.step](args)


if __name__ == "__main__":
    main()
