# Test

Testing compares the results with reference segmentations (labels). Inference itself is described in the [quick start](quickstart.md)
and in [results](results.md).

## 1. Run the methods

`--keep-names` names every result after its scan:

```bash
mirto infer --method reflect dinomaly2 --input-folder scans --output results --keep-names
```

The examples below expect the label of `scans/anna.nii.gz` at `labels/anna.nii.gz`, on the same grid as the scan. Add
`--preprocessed` if the scans are skull-stripped and in SRI24 space, as BraTS scans are.

## 2. Segmentation

```python
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from mirto.evaluation import evaluator


def load(path):
    return np.asarray(nib.load(path).dataobj)


rows = []
for mask in sorted(Path("results").glob("*/*/mask_native.nii.gz")):
    case, method = mask.parts[-3:-1]
    label = load(f"labels/{case}.nii.gz") > 0
    score = load(mask.with_name("map_native.nii.gz"))
    rows.append(dict(case=case, method=method, dice=evaluator.dice(load(mask) > 0, label),
                     auprc=evaluator.auprc(label.ravel(), score.ravel())))
scores = pd.DataFrame(rows)
print(scores.groupby("method")[["dice", "auprc"]].mean())
```

AUPRC does not depend on the threshold; Dice does. AUPRC needs at least one labelled voxel in the scan.

## 3. True or false per volume

```python
found = pd.read_csv("results/summary.csv", dtype={"anomaly": str})
found["anomaly"] = found["anomaly"].str.lower() == "true"
found["reference"] = [bool((load(f"labels/{case}.nii.gz") > 0).any()) for case in found["case"]]
print(found.groupby(["method", "reference"])["anomaly"].mean())
```

The row with reference `True` is the sensitivity; one minus the row with reference `False` is the specificity.

## 4. True or false per slice

`slices.csv` counts slices in SRI24 space, so the labels must be in SRI24 space too. For scans given with `--preprocessed` they are.

```python
tables = []
for file in sorted(Path("results").glob("*/*/slices.csv")):
    case, method = file.parts[-3:-1]
    label = load(f"labels/{case}.nii.gz") > 0
    table = pd.read_csv(file, dtype={"anomaly": str}).assign(method=method)
    table["reference"] = [bool(label[:, :, k].any()) for k in table["slice"]]
    tables.append(table[table["anomaly"] != "not analysed"])
slices = pd.concat(tables)
slices["anomaly"] = slices["anomaly"].str.lower() == "true"
print(slices.groupby(["method", "reference"])["anomaly"].mean())
```

For a ROC curve use `highest_value` (slices) or `volume_sri24_cm3` (volumes) in place of `anomaly`.

## A fair comparison of methods

A comparison also depends on registration, thresholds and other choices. [Evaluation](evaluation.md) explains the protocol of the paper, and the
[reporting checklist](reporting-checklist.md) lists what to report.
