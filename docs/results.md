# Results

One run of `mirto infer` gives four results for every scan and method:

| Result | Where |
| --- | --- |
| [Anomaly map](#anomaly-map) | `map_native.nii.gz`, `map_sri24.nii.gz` |
| [Segmentation](#segmentation) | `mask_native.nii.gz` |
| [True or false per slice](#true-or-false-per-slice) | `slices.csv` |
| [True or false per volume](#true-or-false-per-volume) | `summary.csv`, `result.json` |

## Files

```text
results/
  case_key.csv            case names and input paths
  summary.csv             one row per case and method
  case_001/
    report.html           checks, pictures and numbers in one file; works offline
    preprocessing/
      t2_sri24.nii.gz       skull-stripped T2 in SRI24 space
      brain_sri24.nii.gz    brain mask
      tissue_sri24.nii.gz   tissue map (StRegA only)
      preprocessing.json    checks, notes and the transform
    reflect/
      map_native.nii.gz     anomaly map on the grid of your scan
      mask_native.nii.gz    segmentation on the grid of your scan
      map_sri24.nii.gz      anomaly map in SRI24 space
      slices.csv            one row per axial slice
      result.json           record of the run
```

A scan that was not analysed has a `NOT_ANALYSED.txt` in its case folder. A method that failed leaves a `FAILED.txt` in its folder.
With `--keep-names`, case folders carry the names of the input files instead of `case_001`.

## Anomaly map

Each method scores voxels on its own scale. MIRTO turns the scores into **standard deviations from healthy tissue** (z'): a value of 2
means that the voxel is as unusual as a point 2 standard deviations above the middle of a normal distribution. The healthy tissue is
all brain more than 10 mm away from any tumour label in 24 validation scans of BraTS 2020. UCCD and cDDPM are in addition centred and
scaled within each scan.

The map is 0 outside the brain and where a method does not look ([coverage](methods.md#overview)).

To view it, load your T2 and `map_native.nii.gz` in a NIfTI viewer such as ITK-SNAP, 3D Slicer or FSLeyes.

## Segmentation

`mask_native.nii.gz` is 1 where the map is above the threshold and 0 elsewhere.

The threshold comes from a **false-positive budget**: on the 24 validation scans, the mean volume of healthy tissue above it is 5, 10,
20 or 40 cm3 per scan.

| Option | Threshold |
| --- | --- |
| (none) | for a budget of 20 cm3 |
| `--budget 5`, `10`, `20`, `40` | for that budget; a smaller budget gives a higher threshold and a smaller mask |
| `--threshold Z` | your own value, in standard deviations |

For another threshold after the run, cut the map yourself:

```python
import nibabel as nib
import numpy as np

image = nib.load("results/case_001/reflect/map_native.nii.gz")
mask = np.asarray(image.dataobj) > 3.0
nib.save(nib.Nifti1Image(mask.astype(np.uint8), image.affine), "mask_3.nii.gz")
```

The map is computed in SRI24 space and interpolated to your scan. Small scattered spots shrink or vanish on the way, so
`mask_native.nii.gz` and a mask cut from `map_sri24.nii.gz` can differ in volume. Compact regions change little.

## True or false per slice

`slices.csv` has one row for each axial slice that holds brain:

| Column | Meaning |
| --- | --- |
| `slice` | Index of the axial slice in `map_sri24.nii.gz` and `t2_sri24.nii.gz`, counted from 0 |
| `anomaly` | `true`, `false`, or `not analysed` if the method does not look at this slice |
| `highest_value` | Highest map value in the slice, a slice score for a ROC curve |
| `area_above_threshold_cm2` | Segmented area |
| `area_limit_cm2` | A slice is `true` if its segmented area is larger than this |
| `analysed_area_cm2` | Brain area that the method looked at |

**Rule.** The budget is shared out over the slices in proportion to their brain area. A slice is `true` if its segmented area is
larger than its share, that is, if more of it is segmented than the budget allows for healthy tissue.

```python
import pandas as pd

slices = pd.read_csv("results/case_001/reflect/slices.csv", dtype={"anomaly": str})
print(slices.loc[slices["anomaly"].str.lower() == "true", "slice"].tolist())
```

## True or false per volume

`summary.csv` has one row for each case and method:

| Column | Meaning |
| --- | --- |
| `anomaly` | `true` or `false` for the whole volume |
| `slices_anomalous`, `slices_analysed` | Number of `true` slices, and of slices the method looked at |
| `volume_sri24_cm3` | Segmented volume in SRI24 space, on which the answer is based |
| `volume_limit_cm3` | The volume is `true` if the segmented volume is larger than this |
| `volume_above_threshold_cm3` | Volume of `mask_native.nii.gz` on your scan |
| `threshold`, `highest_value` | Threshold used, and highest value of the map |
| `brain_analysed` | Share of the brain that the method looked at |
| `problem` | `-`, or why the method did not finish |

**Rule.** A volume is `true` if the segmented volume is larger than the budget (20 cm3 unless you give another one).

`--min-volume CM3` sets the limit by hand, for the volume and, shared out in the same way, for the slices. With `--min-volume 0`, one
segmented voxel is enough. With `--threshold`, the limit stays 20 cm3 unless you give `--min-volume` too.

```python
summary = pd.read_csv("results/summary.csv")
print(summary.pivot(index="case", columns="method", values="anomaly"))
```

The rules follow from the budget; they were not tuned on labels. To choose a limit for your own data, compute a ROC curve over
`volume_sri24_cm3` (volumes) or `highest_value` (slices) on labelled validation scans.

## The report

`report.html` shows, for every case:

1. **Preprocessing**: failed checks, notes, a table (brain volume, overlap with the atlas, largest voxel edge, change of volume, fluid
   to white matter signal) and eight slices of the prepared scan.
2. **One part per method**: eight axial slices in SRI24 space. Colour shows values above half of the threshold. A turquoise line
   surrounds the segmentation. One of the slices is the one with the largest segmented area. Below: the answer for the volume, the
   anomalous slices, volume, highest value and threshold.

## `result.json`

The record of one method on one scan: version, SHA-256 of the weights, unit, threshold and its origin, all values of `summary.csv`,
warnings, licence and citation.
