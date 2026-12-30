# Thresholds and calibration

The threshold decides which voxels of the anomaly map become the segmentation. This page shows how to use our thresholds, how to choose
your own, and how to calibrate a method on your dataset.

!!! warning "Thresholds may shift between scanners"
    Our thresholds come from 24 annotated validation scans of BraTS 2020. Another scanner, sequence or preprocessing can change the values of
    a map, and then the same threshold marks more or less tissue. Before you use our thresholds on a new dataset, look at the
    segmentations of a few scans. If they do not fit, choose a new threshold or calibrate, as described below.

## Which way to choose

| You have | Do this |
| --- | --- |
| A few scans and no annotations | Use [our thresholds](#our-thresholds) and compare the budgets by eye |
| A small annotated set | [Choose a threshold from your annotations](#choose-a-threshold-from-your-annotations) |
| 20 or more scans in which the method should find nothing | [Calibrate on your dataset](#calibrate-on-your-dataset) |

Choose the threshold separately for each method, and keep the scans you used for it out of your test.

## Our thresholds

Each method has four thresholds. They are named after a **false-positive budget**: the mean volume of tissue per scan, more than 10 mm away
from any annotation, that lies above the threshold on our validation scans.

```bash
mirto infer --method scrd4ad --input t2.nii.gz --output results                    # budget of 20 cm3
mirto infer --method scrd4ad --input t2.nii.gz --budget 5 --output results_b5      # stricter: smaller segmentation
mirto infer --method scrd4ad --input t2.nii.gz --budget 40 --output results_b40    # less strict: larger segmentation
```

## Your own threshold

`--threshold` takes any value, in the unit of the map (standard deviations):

```bash
mirto infer --method scrd4ad --input t2.nii.gz --threshold 2.6 --output results_t26
```

You can also try values without running the method again. `map_native.nii.gz` is the map before the threshold:

```python
import nibabel as nib
import numpy as np

image = nib.load("results/case_001/scrd4ad/map_native.nii.gz")
mask = np.asarray(image.dataobj) > 2.6
nib.save(nib.Nifti1Image(mask.astype(np.uint8), image.affine), "mask_26.nii.gz")
```

In a viewer such as ITK-SNAP, 3D Slicer or FSLeyes, set the lower limit of the colour scale of the map to see the same effect.

`--min-volume` is a separate choice: the segmented volume above which a scan is called `true`. See
[true or false per volume](results.md#true-or-false-per-volume).

## Choose a threshold from your annotations

This follows the procedure that gave our thresholds, on your own scans.

1. Put the scans in `scans/` and the annotations in `labels/`, with the same file names and on the same grid.
2. Run the method:

    ```bash
    mirto infer --method scrd4ad --input-folder scans --output results --keep-names
    ```

3. Run this in Python. It prints one threshold per false-positive budget, and the threshold with the highest mean Dice:

    ```python
    from pathlib import Path

    import nibabel as nib
    import numpy as np
    from scipy.ndimage import distance_transform_edt

    method = "scrd4ad"
    cuts = np.arange(0.5, 8, 0.05)
    false_volume, dice = [], []
    for file in sorted(Path("results").glob(f"*/{method}/map_native.nii.gz")):
        image = nib.load(file)
        score = np.asarray(image.dataobj)
        label = np.asarray(nib.load(f"labels/{file.parts[-3]}.nii.gz").dataobj) > 0
        size = image.header.get_zooms()[:3]
        far = distance_transform_edt(~label, sampling=size) > 10 if label.any() else ~label
        false_volume.append([(score[far] > c).sum() * np.prod(size) / 1000 for c in cuts])
        if label.any():
            dice.append([2 * (label & (score > c)).sum() / (label.sum() + (score > c).sum()) for c in cuts])

    for budget in (5, 10, 20, 40):
        print(f"budget {budget} cm3: --threshold {cuts[np.argmax(np.mean(false_volume, 0) <= budget)]:.2f}")
    if dice:
        best = np.argmax(np.mean(dice, 0))
        print(f"highest mean Dice ({np.mean(dice, 0)[best]:.2f}): --threshold {cuts[best]:.2f}")
    ```

4. Use the value for all further scans of this dataset: `mirto infer --threshold ...`

A budget limits how much unremarkable tissue is marked. The highest Dice gives the best overlap with your annotations, and depends on
the size of the annotated regions. Decide on one of them before you look at your test scans.

## Calibrate on your dataset

A calibration makes a new conversion from raw score to standard deviations, and new thresholds for all four budgets. After it,
the map and `--budget` refer to your scans instead of ours. No annotations are needed.

1. **Collect the calibration scans.** Take 20 or more scans in which the method should find nothing, from the scanner and
   sequence of your dataset. All brain tissue in them is counted as normal. Do not use scans the network was trained on.

2. **Get the network into a folder you can write to.** The calibration is stored next to the weights.

    With the container:

    ```bash
    apptainer exec --bind $PWD:/work --pwd /work mirto.sif cp -r /opt/mirto/weights/scrd4ad my_scrd4ad
    chmod -R u+w my_scrd4ad
    ```

    With the Python installation:

    ```bash
    mirto weights fetch --method scrd4ad --folder my_weights
    mv my_weights/scrd4ad my_scrd4ad
    ```

    Keep the weights of the [installation](install.md) as well: REFLECT, MAD-AD and AnomalyDINO take their fixed networks from there.

    A network from `mirto train` or `mirto finetune` is in such a folder already.

3. **Calibrate.** Raw scans are prepared first; add `--preprocessed` if they are skull-stripped and in SRI24 space.

    ```bash
    mirto calibrate --method scrd4ad --weights my_scrd4ad --data calibration_scans
    ```

    This writes `scrd4ad.npz` (the conversion) and `thresholds.json` (the thresholds) into `my_scrd4ad`. The weights do not change.

4. **Run the method with this folder:**

    ```bash
    mirto infer --method scrd4ad --weights my_scrd4ad --input t2.nii.gz --output results
    mirto infer --method scrd4ad --weights my_scrd4ad --input t2.nii.gz --budget 10 --output results_b10
    ```

5. **Check the result.** Look at the segmentations of a few scans that were not used in step 3. If you have annotations as well, you can
   [choose a threshold from them](#choose-a-threshold-from-your-annotations) on the newly calibrated maps.

Repeat the calibration for each method, and when the scanner, the sequence or the preprocessing changes. To go back to our thresholds,
leave `--weights` out.
