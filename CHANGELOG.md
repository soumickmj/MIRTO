# Changelog

All notable changes to this project are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
The project uses semantic versioning once it reaches 1.0.0; until then, any minor version can change an interface.

## [Unreleased]

### Documentation

- [Thresholds and calibration](docs/thresholds.md): our thresholds, other thresholds, a threshold from annotated scans, and the calibration of a
  method on your dataset.
- [Recommendations and limitations](docs/limitations.md), and notes on single methods.
- [Orientation](docs/methods.md#orientation) of the training volumes of each released network.

## [0.3.0] - 2026-12-30

### Added

- The container trains and fine-tunes all nine methods: `mirto train` and `mirto finetune`, also in the menu. Fine-tuning starts from the
  released weights, and changes all weights or, with `--lora`, trains an addition of low rank.
- `mirto infer --weights` runs a network of your own, `mirto calibrate` makes its calibration table and thresholds, and `mirto convert` converts
  the result of the training code.
- Training outside the container: `setup.sh` sets up each of the eight methods from their authors, `--weights` starts from the released weights,
  `--lora` trains an addition of low rank, `make_splits.py` and `skull_strip.py` prepare the scans.
- Installation instructions for uv, pip, conda and Poetry.

### Fixed

- Python installation: the download of the HD-BET weights failed when the server did not name the file size.

## [0.2.0] - 2026-12-23

### Added

- An answer true or false per slice (`slices.csv`) and per volume (`summary.csv`, `result.json`, report), and `--min-volume`.

### Changed

- The Python package has a standard layout below `src/mirto`: `methods`, `registry`, `core`, `inference`, `evaluation`, `hub`, `data`.
  The evaluator is now `mirto.evaluation.evaluator`. Maps, thresholds and weights are the same as in 0.1.0.
- The documentation is about the methods and their results.

## [0.1.0] - 2026-12-23

First version.

### Added

- The `mirto` command with a menu and `list`, `info`, `infer`, `preprocess`, `check`, `licences`, `weights` and `upstream`.
- Nine unsupervised anomaly segmentation methods for T2-weighted brain MRI: REFLECT, UCCD, cDDPM, AnomalyDINO, SCRD4AD, MAD-AD,
  Dinomaly2, IterMask3D and StRegA.
- Preprocessing from raw DICOM or NIfTI: HD-BET, FSL FLIRT to SRI24, quality checks; maps returned to the original scan.
- Calibrated maps, thresholds for false-positive budgets of 5, 10, 20 and 40 cm3, and an HTML report.
- The evaluator and the multiverse analysis of the MIRTO protocol, analysis scripts and training notes.
- Apptainer recipe of the `mirto` image.
- Documentation, NOTICE and CITATION.cff.

