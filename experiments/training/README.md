# Training the nine methods

One folder per method, each with a README, a patch against the pinned upstream commit (`changes.patch`, where upstream files had to change) and our own scripts. The authors' code is not copied here: `setup.sh` clones it at the commit given, applies the patch, copies in our files and installs the packages. The patches contain the changes needed for training, fine-tuning (also with LoRA) and data loading only.

    uv venv --python 3.11 && . .venv/bin/activate          # pip, conda and Poetry: see the guide
    bash setup.sh madad                                    # or any other method of the table except StRegA

In the container all of this is in place, and `mirto train` and `mirto finetune` run it.

**Guide with all commands: [train and fine-tune](../../docs/training.md).**

| File | Purpose |
|---|---|
| `setup.sh` | Sets up one method |
| `skull_strip.py` | Skull-strips a folder of raw scans |
| `make_splits.py` | Makes the folder layout, masks and tables that UCCD and cDDPM read, from a folder of scans |

The commands shown switch Weights & Biases logging off.

| Method | Upstream | Commit | Upstream licence | Training data of the released weights | Entry point |
|---|---|---|---|---|---|
| [REFLECT](reflect/) | https://github.com/farzad-bz/REFLECT | `6e05909e42390fedbaadc57a472c8e4a07f946d2` | none stated | IXI T2, Guys and HH (504) | `train_REFLECT.py`, `train_REFLECT-2.py` |
| [MAD-AD](madad/) | https://github.com/farzad-bz/MAD-AD | `df05cd070100e83c07e3b433e263ebdd4bbe1175` | none stated | IXI T2, Guys (287 train, 32 validation) | `train-MAD-AD.py` |
| [UCCD](uccd/) | https://github.com/CristianoPatricio/unsupervised-contrastive-cond-diff | `a14f764c7d63698ff3f1d0785f09ee1921ea366d` | none stated | IXI T2, Guys and HH (323 train, 80 validation) | `run.py` |
| [cDDPM](cddpm/) | https://github.com/FinnBehrendt/Conditioned-Diffusion-Models-UAD | `c5904a71ffd76900a0fd05da9d8a571fbeb2a146` | none stated | IXI T2, HH and Guys (361 train, 92 validation) | `run.py` |
| [AnomalyDINO](anomalydino/) | https://github.com/dammsi/AnomalyDINO | `b9d1c2648e3a5247437d4d953d907a8f3d994457` | Apache-2.0 | 50 IXI T2 volumes (memory bank) | `run_brain_anomalydino.py` |
| [SCRD4AD](scrd4ad/) | https://github.com/MedAITech/SCRD4AD | `cc64fa946ee22b4f43639b8b5a6597fce0d7f00b` | "academic research use" (README), no licence file | IXI T2, HH (185) | `train_nifti.py` |
| [Dinomaly2](dinomaly2/) | https://github.com/guojiajeremy/Dinomaly2 | `1745c613a7079117798fdba42c6664d9f45820ce` | Apache-2.0 (README) | MOOD T1, IXI HH T1 and T2 (1,168) | `dinomaly_brain.py` |
| [IterMask3D](itermask3d/) | https://github.com/ZiyunLiang/IterMask3D | `3082266aee078797ced8fac6ddb24628810ad279` | MIT (README) | IXI T2, Guys and HH (504) | `train.py` |
| [StRegA](strega/) | https://github.com/soumickmj/StRegA | `1ae7487d6ecc3d221df0b9afa9b5f5f2911c678b` | none stated | FAST maps of MOOD, IXI T1 and T2 (1,809) | `scripts/run_training.py` |

## Healthy training data

Datasets: IXI (https://brain-development.org/ixi-dataset/) and MOOD (Medical Out-of-Distribution analysis challenge). Neither is redistributed here.

- **IXI, skull stripping:** HD-BET. For T1: `hd-bet -i IN -o OUT --postfix _brain -device cuda --disable_tta`.
- **Tissue segmentation (FSL FAST):** used as input for StRegA and as brain masks for UCCD and cDDPM. For IXI T1: `fast -t 1 -n 3 -H 0.1 -o OUT/base INPUT`.
- **MOOD:** the volumes were used as distributed; FAST maps were computed for them.
- **No registration to SRI24 and no N4 bias correction** was applied to the training volumes; they keep their native geometry (IXI T2 256 x 256 x 130 at 0.94 x 0.94 x 1.25 mm, MOOD 256 x 256 x 256).

Intensity scaling, slice selection and resizing differ between methods and are given in each README.

## Split files

`splits/` holds IXI subject ids (columns `ixi_id`, `contrast`, `split`). `heldout_healthy` marks healthy volumes kept out of training and validation.
