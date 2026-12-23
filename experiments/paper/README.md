# Analysis scripts of the MIRTO paper

The scripts recompute the analyses of the paper from anomaly maps that have already been brought to
one grid. They contain no data, model or result. They use `mirto.evaluation.evaluator` and
`mirto.evaluation.multiverse`. They are a consolidated re-implementation of the study code, written
to run on any cohort. The per-subject counts and lesion hits of `score_maps.py` matched those of the
study code where compared (one subject, three thresholds, all post-processing arms); the tables of
the later scripts have not been re-run against the study's.

## Data

BraTS 2020 and BraTS 2021 are not distributed here; request them from the organisers. The IXI and
MOOD data used for training are subject to their own terms. You also need the maps of the methods
(see the rest of this repository), brought to the common grid (240 x 240 x 155 voxels of 1 mm;
`mirto.core.geometry`).

```
$MIRTO_DATA/
  val/<subject>/ ...            validation subjects (thresholds are chosen on these only)
  test/<subject>/
    ref.nii.gz                  tumour labels on the common grid (> 0 is tumour; 2 = oedema if kept)
    brain.nii.gz                brain mask
    maps/<method>.nii.gz        anomaly map
    fov/<method>.nii.gz         optional: field of view of the method
    own_ref/<method>.nii.gz     optional: the method's own reference, mapped to the common grid
    rt_ref/<method>.nii.gz      optional: ref after a round trip through the method's grid
    t2.nii.gz, flair.nii.gz     optional: intensity baselines and T2 contrast
```

Every file is a NIfTI volume on the common grid; validation and test folders have the same layout.
The paper used 24 validation and 312 test subjects of BraTS 2020.

Folders come from `--data` / `--results` or from `MIRTO_DATA` / `MIRTO_RESULTS`. `--exclude` leaves
subjects out. All resampling is seeded (20260922; 20260928 for the training-set selection).

## Order of use

statsmodels (for the GEE fit) and R with lme4 and logistf (for `detection_glmm.R`) are not
dependencies of the package; install them if you want those fits.

```
python score_maps.py --jobs 8                      # needed by everything below
python registration.py
python diagnostics.py
python multiverse_analysis.py --declared METHOD=MM3 ...
python operating_points.py
python comparisons.py --data $MIRTO_DATA
python post_processing.py
python slice_level.py
python lesions.py
Rscript detection_glmm.R $MIRTO_RESULTS            # needs R with lme4 and logistf
```

`score_maps.py` labels connected components at 201 thresholds for every subject, so it takes a long
time on a full cohort; use `--jobs`.

## Paper item, script, inputs, output

| Paper item | Script | Inputs | Output (in the results folder) |
|---|---|---|---|
| Registration gate (3.1; Tables 14, 15) | `registration.py` | ref, brain, maps, own_ref, fov | `registration_gate.csv`, `registration_method.csv` |
| Voxel volume used for cm3 figures | `registration.py`; `multiverse_analysis.py --declared` | ref header; declared values | `voxel_volume.csv`; volume axis |
| Round trip (Table 21); through-plane offset (Table 20) | `registration.py` | rt_ref; maps | `registration_gate.csv`, `through_plane_offset.csv` |
| Fault injection and diagnostic power, H7 (Tables 16, 17; Fig. 4) | `diagnostics.py` | data, scores | `injections.csv`, `diagnostics.csv`, `diagnostic_power.csv` |
| Tie audit, spatial randomisation (Tables 22, 23) | `diagnostics.py` | data, scores | `tie_audit.csv`, `randomisation.csv` |
| Subject exclusion, field-of-view subset (Tables 18, 19) | any script with `--exclude` | list of subjects | the same tables, to be compared |
| Multiverse, H1, H2, Kendall (3.2; Tables 3, 13, 25-28; Figs. 5, 6) | `multiverse_analysis.py` | scores | `multiverse_summary.csv`, `within_metric.csv`, `universe_scores.csv`, `orders.csv`, `baseline_outranking.csv`, `multiverse_universes.npz` |
| Operating points, transfer gap H6, risk control H8, random splits (3.3; Tables 4, 5, 29-32; Fig. 7) | `operating_points.py` | scores | `operating_points.csv`, `transfer_gap.csv`, `risk_control.csv`, `random_splits.csv` |
| Model comparisons, slice summaries (3.4; Tables 6, 33-36; Fig. 8) | `comparisons.py` | scores (data for slice summaries) | `reference_values.csv`, `contrasts.csv`, `holm_families.csv`, `slice_summaries.csv` |
| Post-processing, H5 (3.5; Tables 7, 37, 38; Fig. 9) | `post_processing.py` | scores | `decomposition.csv`, `pruning_effect.csv` |
| Slice-level detection, H9 (3.6; Tables 8, 39, 40; Fig. 10) | `slice_level.py` | scores | `slice_level.csv` |
| Lesions, purity rule, H4 (3.5, 3.7; Tables 38, 41-47; Fig. 11) | `lesions.py`, `detection_glmm.R` | data, scores | `lesion_sensitivity.csv`, `lesion_definitions.csv`, `sensitivity_by_post_processing.csv`, `purity_rule.csv`, `missed_jaccard.csv`, `error_modes.csv`, `upper_bounds.csv`, `detection_models*.csv` |
| Intensity baselines, H3 (3.8; Tables 48-50; Fig. 12) | `comparisons.py`, `multiverse_analysis.py` | scores with `t2`, `flair` | `contrasts.csv`, `baseline_outranking.csv` |
| Training data (3.9; Tables 56-62; Fig. 13) | `training_data.py` (below) | one results folder per training set | `training_*.csv` |
| Latent aggregation for REFLECT (3.10; Tables 51-53; Fig. 14) | `latent_aggregation.py` (below) | REFLECT residuals | `latent_*.csv` |

### Training data

Put the maps of each training set in `<subject>/maps_<set>/<method>.nii.gz`, then for every set:

```
python score_maps.py --maps maps_IXI-HH+Guys --results runs/IXI-HH+Guys
python multiverse_analysis.py --results runs/IXI-HH+Guys
python comparisons.py --results runs/IXI-HH+Guys          # common-set contrasts
```

and finally

```
python training_data.py --sets IXI-HH+Guys=runs/IXI-HH+Guys MOOD+IXI=runs/MOOD+IXI ...
```

The verdicts of the hypotheses for one training set (Table 62) follow from the tables in its folder.

### Latent aggregation

```
python latent_aggregation.py build
python score_maps.py --maps maps_latent --results runs/latent
python latent_aggregation.py evaluate --results runs/latent
```

The residuals are described in the help of the script; this repository does not export them.

## Not covered

* Figures: the scripts write the numbers behind the figures, not the plots. Figs. 1-3 are schematics.
* The 2^4 geometry factorial (Table 24) needs each method's native-grid export and the earlier,
  faulty transforms.
* Tables 12 and 14 (the uncorrected cDDPM mapping) and the other illustrations of faulty pipelines
  need those pipelines.
* The cohort summary (Table 10) and the voxel-count check against each method's own files (Table 11);
  only the reference header is checked here.
* The per-subject mean false-positive volume of Table 46.
* Compute cost (Table 55) is a measurement of the original runs.
* The appendix table on local contrast of small lesions (Table 54).

## Differences from the study code

* One script per analysis; per-subject counts are computed once by `score_maps.py`.
* Upper bounds take predicted components as they are, on a threshold grid of step 0.01 (per lesion)
  and 0.005 (per subject).
* Realised-burden curves use the 0.005 threshold grid, with linear interpolation where an exact burden
  is needed; the study used a 0.001 grid for some of them.
* `post_processing.py` adds a bootstrap interval to the pruning effect; the paper judged H5 on point
  estimates.
* The Firth fit in `lesions.py` reports Wald intervals; `detection_glmm.R` gives the profile
  likelihood intervals. The variational Bayes mixed model is not included.
* The legacy validation rules of the training-set selection are computed on the common grid.
