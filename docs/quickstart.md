# Quick start

This page assumes that `mirto-0.3.0.sif` is in your current folder ([container](containers.md)). With a
[Python installation](install.md), write `mirto` in place of `apptainer run ... mirto-0.3.0.sif`.

## 1. Check the installation

```bash
apptainer run --nv mirto-0.3.0.sif check
```

It prepares a raw T2 scan from the IXI dataset, runs every method, and compares the maps with stored ones. At the end it prints one
line per test, marked `ok` or `FAILED`.

## 2. Look at the methods

```bash
apptainer run mirto-0.3.0.sif list
apptainer run mirto-0.3.0.sif info reflect
```

## 3. Run one method on a scan

```bash
apptainer run --nv --bind /path/to/my/scans:/data:ro --bind $PWD:/work --pwd /work mirto-0.3.0.sif \
    infer --method reflect --input /data/t2.nii.gz --output results
```

The scan is prepared (brain extraction and registration), the method runs, and the answer is printed. The line has this form:

```text
    case_001: anomaly true, 65.4 cm3 above the threshold, 71 of 139 slices anomalous
```

## 4. Take the result you need

| You need | File |
| --- | --- |
| The segmentation | `results/case_001/reflect/mask_native.nii.gz` |
| The anomaly map | `results/case_001/reflect/map_native.nii.gz` |
| True or false per slice | `results/case_001/reflect/slices.csv` |
| True or false per volume | `results/summary.csv`, column `anomaly` |
| Pictures and numbers on one page | `results/case_001/report.html` |

[Results](results.md) explains the files, the decision rules and how to change them.

## 5. Several methods or scans

```bash
apptainer run --nv --bind /path/to/my/scans:/data:ro --bind $PWD:/work --pwd /work mirto-0.3.0.sif \
    infer --method all --input-folder /data --output results_all
```

With `--input-folder`, every NIfTI file in the folder is one scan, and so is every subfolder (one DICOM series or one NIfTI file
each). `results_all/summary.csv` has one row per case and method.

## 6. Fine-tune a method on your own scans

```bash
apptainer run --nv --bind /path/to/my/scans:/data:ro --bind $PWD:/work --pwd /work mirto-0.3.0.sif \
    finetune --method madad --data /data/healthy --output my_madad --lora
apptainer run --nv --bind /path/to/my/scans:/data:ro --bind $PWD:/work --pwd /work mirto-0.3.0.sif \
    infer --method madad --weights my_madad --input /data/t2.nii.gz --output results_mine
```

`/data/healthy` holds T2 scans of healthy people. Without `--lora`, all weights are trained; `train` in place of `finetune` starts a new network.
[Train and fine-tune](training.md) has the settings.

## With the menu

Start the image without a command and answer the questions. The menu prints the command it will run, so you can copy it into a
script. A batch job has no terminal and needs the command.
