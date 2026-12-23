# Hypotheses and decision criteria

This page records the hypotheses of the MIRTO paper in the form in which they were fixed before the
corresponding analyses were run. Verdicts are in the paper (Tables 9 and 63), not here.

## Status of the evidence

**All tests reported in the paper are exploratory.** The same 312 test subjects served to develop the
protocol and to test these hypotheses. An explicit criterion stops a hypothesis being bent to fit its
outcome; it cannot remove the influence of other analyses of the same cohort. The only analysis planned
as confirmatory, a single run on a hold-out set, was not carried out: no untouched BraTS 2020 subjects
remained. Confirmation requires a new cohort, evaluated under a protocol that fixes the training set and
every threshold rule in advance.

| Set | Fixed on | Status |
|---|---|---|
| H1 to H9, with decision criteria | 22 September 2026 | exploratory, explicit criteria |
| Addendum on the multiverse (H1, H2) | 23 September 2026 | written before any universe was assembled |
| Training-set axis and paired comparisons (analysis plans) | 25 September 2026 | exploratory, no verdicts |
| Secondary hypotheses S1 to S8 | 28 September 2026 | exploratory replication predictions |
| Training-set selection stability (analysis plan) | 28 September 2026 | descriptive, no test |
| Hypotheses of individual experiments | wording not separately dated | exploratory, judged from intervals |

## Primary hypotheses (fixed 22 September 2026)

At the time of fixing, none of the following had been run: the fault-injection study, the multiverse,
the lesion-detection analysis, the hold-out run, the risk-control analysis, the scoring of the intensity
baselines, the threshold-transfer analysis and the matched-pair slice estimator.

**What had already been seen and bears on a hypothesis.** For H6, both of its inputs at 20 cm3 with plain
thresholding (test Dice at the test-matched threshold and at the validation threshold) had already been
computed. For H9, the stratified (not the matched-pair) version of the covariate-only check had already
been computed.

| Id | Hypothesis and decision criterion |
|---|---|
| H1 | Ranking instability: at least one pair of methods changes order in at least 20 % of defensible universes (bootstrap 95 % lower bound at least 0.20). |
| H2 | Evaluation dominance: the evaluation axes, with their method interactions, explain more variance than method identity (non-overlapping intervals). |
| H3 | Intensity baseline: the z-scored T2 baseline is within 0.05 mean Dice of at least one model at 20 cm3 and matched realised false-positive volume (paired interval within ±0.05). |
| H4 | Contrast dependence: the odds of detecting a lesion rise with T2 contrast and with oedema fraction, independently of volume, in every residual-based method (both effects above 0, confidence interval excluding 0). |
| H5 | Pruning trade-off: the effect of hysteresis with persistence pruning on detection is positive at 5 cm3 and negative at 40 cm3 for every method with a baseline Dice of at least 0.3 (both intervals of the predicted sign). |
| H6 | Test-tuning optimism: the test-matched threshold overstates mean Dice, relative to the validation threshold, by at least 0.02 at 20 cm3 (lower bound at least 0.02). |
| H7 | Diagnostic power: rank stability (D1) and the anti-location rate (D3) each detect in-plane flips and transposes with at least 95 % power at no more than 5 % false alarms, with 60 subjects. |
| H8 | Conformal control: conformal risk control calibrated on the 24 validation subjects keeps the exceedance on the 312 test subjects at or below α + 0.02 where the test-matched nominal budget is exceeded by more than 20 % of subjects. |
| H9 | Anatomy adjustment: scorers that see only covariates obtain a matched-pair covariate-adjusted AROC within 0.50 ± 0.02. |

## Addendum on the multiverse analysis (fixed 23 September 2026)

It settles details that H1 and H2 leave open.

1. **Axes and levels.** Reference: canonical tumour mask; the method's own reference mapped to the
   canonical grid; round trip of the canonical mask through the method's grid. Support: full canonical
   brain; method field of view intersected with the brain. Voxel volume: true 1 mm3; the value declared by
   the method's original pipeline. Threshold rule: selected on validation; conformal risk control with
   α = 0.10 on validation; test-matched mean false-positive volume; fixed 0.5; per-subject optimum.
   Budget: 5, 10, 20, 40 cm3. Post-processing: plain threshold; hysteresis; hysteresis with pruning.
   Lesion definition: 6-connectivity with a 50 mm3 floor; 26-connectivity with the floor;
   6-connectivity without floor. Hit criterion: IoU at least 0.10, 0.25, 0.50, or any overlap.
   Aggregation: subject mean, subject median, pooled. Metric: Dice, voxel AUROC, voxel AUPRC, lesion
   sensitivity, slice AUROC (marginal), slice AUROC (adjusted, stratified quintile estimator).
2. **Defensible set** (used for H1 and H2): canonical reference; true voxel volume; threshold selected on
   validation, conformal or test-matched; all levels of the other axes. The remaining levels enter only the
   contrast over all universes.
3. A universe is a full tuple of axis levels. An axis that does not affect a metric replicates its value,
   which keeps the design balanced. A second, exploratory weighting counts each distinct metric value once.
4. H1 and H2 concern the four learnt methods, each in the training configuration in use at the time,
   which had been selected on the test subjects (changed on 28 September, see below). The T2 and FLAIR
   intensity maps are scored identically (canonical reference only) and reported separately.
5. **H1 statistic.** For each pair (a, b), flip share = [min(#{a > b}, #{b > a}) + 0.5 #{a = b}] / #universes
   over the defensible set; the statistic is the maximum over the six pairs. Supported if its 2.5th
   bootstrap percentile is at least 0.20. Ties: |a - b| < 1e-9.
6. **H2 decomposition.** On the balanced defensible design (universe by method), sums of squares by
   marginal means: method main effect; each axis main effect; each axis-by-method interaction; the
   remainder is all other interactions. Axis share = sum of (axis main + axis-by-method) / total; method
   share = method / total. Supported if the 95 % intervals of the two shares do not overlap and the axis
   share exceeds the method share.
7. **Bootstrap.** 1,000 subject resamples (not 10,000, for reasons of compute), seed 20260922, the same
   resamples for every universe and method; the test-matched threshold is selected again in every
   replicate; the validation and conformal thresholds are fixed.
8. Reference universe for Kendall's tau-b: canonical reference, full support, true volume, validation
   threshold, 20 cm3, plain threshold, 6-connectivity with floor, IoU 0.10, subject mean, Dice.
9. Pooled AUROC and AUPRC are computed from per-subject score histograms with 4,096 equal bins on the
   normalised score in [0, 1]; the binning error is reported as the largest per-subject difference between
   binned and exact AUROC.
10. Maps are normalised per subject to [0, 1] by their minimum and maximum inside the evaluation support.

## Change of primary training set (28 September 2026)

The statements and decision rules of H1 to H9 were left unchanged, and all four methods were then
evaluated after training on the same healthy data (IXI-HH+Guys), chosen for matching the test contrast
(T2) and using all in-contrast data available. Disclosure: training configurations had originally been
chosen on the test subjects, and the choice of IXI-HH+Guys, although justified without reference to any
score, was made after test results of all configurations had been visible.

## Secondary hypotheses (fixed 28 September 2026)

Fixed before the per-method tables of UCCD and AnomalyDINO trained on IXI-HH+Guys were computed; the
multiverse values and paired contrasts for that training set had already been observed. A prediction
holds if the sign, and whether the interval excludes 0, both match. There is no multiplicity correction.
Unless stated otherwise, 20 cm3 and the validation threshold.

| Id | Quantity | Prediction |
|---|---|---|
| S1 | UCCD: threshold-relaxation term of the post-processing gain at matched realised false-positive volume | above 0, interval excludes 0, and larger than the fixed-threshold term |
| S2 | AnomalyDINO: total gain from hysteresis with pruning over the plain threshold | at most 0 (point estimate) |
| S3 | UCCD and AnomalyDINO: above-floor lesion sensitivity with hysteresis and pruning | decreases for both |
| S4 | UCCD: sensitivity for small lesions (below 17,414.67 mm3) | below 0.10 |
| S5 | Jaccard index of the missed-lesion sets of UCCD with REFLECT and with cDDPM | at least 0.70 |
| S6 | UCCD at 5 cm3: Dice at the test-matched threshold minus Dice at the validation threshold | above 0, interval excludes 0 |
| S7 | In-plane flips lower UCCD voxel AUROC; an antero-posterior flip does not lower AnomalyDINO slice-level AUROC | both as stated |
| S8 | UCCD and AnomalyDINO: matched-pair AROC (0.2 SD caliper), observed minus borrowed-map | above 0, interval excludes 0 |

## Analysis plans fixed for later experiments (exploratory)

These fixed quantities and conventions; they carried no hypothesis verdict.

**Paired comparisons (25 September 2026).** The point estimates of the reference cells were already known;
no interval or p-value had been computed. Fixed: Dice at 5, 10, 20 and 40 cm3 (mean, median, pooled;
validation, test-matched and interpolated thresholds) and voxel AUROC and AUPRC; the six model pairs and
model-against-baseline contrasts; 10,000 paired resamples; Holm adjustment within declared families; a
sensitivity analysis without the one subject that fails the registration overlap floor.

**Training set as an axis (25 September 2026).** Fixed while the additional scorings were running and before
any of their output had been read: all four methods on each of five training sets; flip shares, variance
shares with the training set as an extra axis, order change and Kendall's tau-b against the then primary
set; a per-method choice of training set on validation subject-mean Dice at 20 cm3 (secondary: voxel
AUPRC).

**Stability of choosing a training set (28 September 2026).** The point choice of each validation rule and
the test values of all training sets were already known; no resampled frequency had been seen. Fixed:
10,000 resamples of the validation subjects (seed 20260928), with every fitted threshold refitted in each;
six rules (median slice Dice, pooled Dice, median volume Dice, mean volume Dice at 20 cm3, voxel AUPRC,
and the leave-one-subject-out form of the fourth); selection frequency, test regret and joint choices; a
choice is called stable if the point choice is selected in at least 80 % of resamples.

## Hypotheses of individual experiments (exploratory)

These are stated in the paper with the experiments concerned. They were not part of the dated sets above.

* **Within metrics** (multiverse): since H2 pools metrics on different scales, the shares within each metric
  are the informative decomposition.
* **Comparisons:** with geometry gated and operating points explicit, the residual models still differ in
  ways that hold across operating points for some metrics but not others; where pooled and subject-mean
  Dice disagree, the method gaining more from pooling is the one whose Dice is concentrated in subjects
  with large predicted plus reference volume.
* **Post-processing:** a gain measured at equal burden may come largely from relaxing the plain threshold.
* **FLAIR baseline:** a score normalised per subject can rank voxels well within subjects yet pool poorly.
* **Training data:** if the healthy training set were a neutral background, changing it for every method
  alike would leave contrasts between methods unchanged, and a per-method choice made on validation data
  would be stable under resampling of the validation subjects.
* **Latent aggregation (REFLECT):** aggregating the four latent channels by their disagreement sharpens the
  map and raises Dice at equal burden. The median absolute deviation is retained as the recommended
  aggregation only if its interval does not overlap that of the best other aggregation.
