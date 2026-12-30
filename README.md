# MIRTO

Nine unsupervised anomaly segmentation methods for T2-weighted brain MRI behind one command, and an evaluation protocol that shows how
much a comparison of such methods depends on the way it is measured.

**MITRA Project: Multiverse Investigation of Training, Registration and Assessment choices**

The weights of the paper are included, and every method can be trained or fine-tuned on scans of your own. Fine-tuning changes all
weights or, with LoRA, trains a small addition to them (all methods but AnomalyDINO, which has a memory bank in place of a trained network).

The methods learn from healthy brains only. For each scan they give:

- an **anomaly map**, one number per voxel;
- a **segmentation** of the anomalous voxels;
- **true or false for every slice**;
- **true or false for the whole volume**.

Research use only.

Paper: [arXiv:2610.02136](https://arxiv.org/abs/2610.02136) · Project page: [soumickmj.github.io/MIRTO](https://soumickmj.github.io/MIRTO/) ·
Documentation: [mirto.readthedocs.io](https://mirto.readthedocs.io)

## Contents

[The image](#the-container-image) · [Use it](#use-the-container) · [Train and fine-tune](#4-train-or-fine-tune-on-your-own-scans) · [Results](#what-comes-out) · [Common tasks](#common-tasks) ·
[The nine methods](#the-nine-methods) · [Python installation](#install-it-in-python) · [Evaluation protocol](#the-evaluation-protocol) ·
[Folders](#what-is-in-this-repository) · [Help](#when-something-goes-wrong) · [Licence](#licence) · [Citation](#how-to-cite)

## The container image

A container image is one file that holds the program and everything it needs. You run it with
[Apptainer](https://apptainer.org/) or Singularity. There is no Docker image.

`mirto-0.3.0.sif` (11.6 GB) holds all nine methods with their weights, and what is needed to train and
fine-tune them. It works without internet.

*Weights* are the numbers a network learnt during training. Without them a method cannot run.

## Use the container

You need Linux with Apptainer or Singularity. An NVIDIA graphics card (GPU) makes the methods much faster. Many clusters call the
program `singularity`; the commands here work with both.

### 1. Get the image

```bash
apptainer pull https://huggingface.co/soumickmj/MIRTO-containers/resolve/main/mirto-0.3.0.sif
```

Download page: [huggingface.co/soumickmj/MIRTO-containers](https://huggingface.co/soumickmj/MIRTO-containers). Then
[check the file](docs/containers.md#check-the-download).

### 2. Try it

```bash
apptainer run mirto-0.3.0.sif list          # the nine methods
apptainer run --nv mirto-0.3.0.sif check    # run everything on a built-in scan
```

`check` compares the new maps with stored ones and prints `ok` or `FAILED` for each method. It takes about ten
minutes with a GPU. `--nv` passes the GPU to the container. Leave it out on a computer without one.

### 3. Work with your own scan

```bash
apptainer run --nv --bind /path/to/my/scans:/data:ro --bind $PWD:/work --pwd /work mirto-0.3.0.sif
```

Replace `/path/to/my/scans` with the folder that holds your scans. Inside the container that folder is called `/data`, and the
program can only read it. Your current folder is called `/work`, and the results go there.

This line opens a menu. You answer with numbers and Enter:

```text
What do you want to do?
  1  Run methods on one scan
  2  Run methods on a folder of scans
  3  Fine-tune a method on scans of healthy people
  4  Train a method from the start
  5  Run a network that was trained here
  6  Show the methods
  7  Check that everything works here
  8  Licences and how to cite
  q  Quit
```

For choice 1 the menu asks for the scan (type the path inside the container, for example `/data/t2.nii.gz`), whether it is
already skull-stripped and in SRI24 space (answer `n` if it is not, or if you are not sure: the scan is then prepared for you),
which methods (numbers or names; `?1` shows the details of method 1), how strict the threshold is, and a folder for the results.
It then shows the matching command and asks before it starts.

The same as a command, without the menu:

```bash
apptainer run --nv --bind /path/to/my/scans:/data:ro --bind $PWD:/work --pwd /work mirto-0.3.0.sif \
    infer --method reflect cddpm --input /data/t2.nii.gz --output results
```

### 4. Train or fine-tune on your own scans

All nine methods can be trained and fine-tuned with this image. Nothing has to be installed. You need an NVIDIA GPU and a folder with T2 scans of
healthy people, here `healthy` in `/path/to/my/scans`:

```bash
# fine-tune: go on from the released weights
apptainer run --nv --bind /path/to/my/scans:/data:ro --bind $PWD:/work --pwd /work mirto-0.3.0.sif \
    finetune --method madad --data /data/healthy --output my_madad

# fine-tune with LoRA: the released weights stay fixed, a small addition is trained
apptainer run --nv --bind /path/to/my/scans:/data:ro --bind $PWD:/work --pwd /work mirto-0.3.0.sif \
    finetune --method madad --data /data/healthy --output my_madad_lora --lora

# train a new network from the start
apptainer run --nv --bind /path/to/my/scans:/data:ro --bind $PWD:/work --pwd /work mirto-0.3.0.sif \
    train --method madad --data /data/healthy --output my_madad_new

# run your network
apptainer run --nv --bind /path/to/my/scans:/data:ro --bind $PWD:/work --pwd /work mirto-0.3.0.sif \
    infer --method madad --weights my_madad --input /data/t2.nii.gz --output results_mine
```

The scans are prepared, the network is trained with the code of its authors, and the calibration and thresholds are made for it. Settings, lengths and
batch sizes: [train and fine-tune](docs/training.md).

## What comes out

```text
results/
  summary.csv             one row per scan and method: true or false for the volume, volumes, threshold
  case_key.csv            which case is which input file (may hold names)
  case_001/
    report.html           pictures and numbers on one page
    preprocessing/        the skull-stripped T2 in SRI24 space, the brain mask, the checks
    reflect/
      mask_native.nii.gz    segmentation on your original scan
      map_native.nii.gz     anomaly map on your original scan
      map_sri24.nii.gz      anomaly map in SRI24 space
      slices.csv            true or false for every axial slice, with score and area
      result.json           method, threshold, volumes, warnings, licence
```

| Result | How it is decided | Change it with |
| --- | --- | --- |
| Segmentation | Map value above a threshold, set for a mean false-positive volume of 20 cm3 on validation scans | `--budget 5\|10\|20\|40` or `--threshold` |
| Volume | `true` if more than that budget is segmented | `--min-volume` |
| Slice | `true` if more than its share of the budget is segmented, by brain area | `--min-volume` |

A map value is the distance from healthy tissue in standard deviations. All files, columns and rules: [results](docs/results.md).

## Common tasks

In a container, write `apptainer run --nv --bind /path/to/my/scans:/data:ro --bind $PWD:/work --pwd /work mirto-0.3.0.sif` in
place of `mirto`, and give input paths below `/data`.

```bash
# several scans at once: NIfTI files, or one subfolder per scan
mirto infer --method all --input-folder scans --output results

# a DICOM series: give the folder that holds the T2 series only
mirto infer --method reflect --input dicom/t2_series --output results

# a scan that is already skull-stripped and in SRI24 space, as BraTS scans are
mirto infer --method reflect --input t2_prepared.nii.gz --preprocessed --output results

# another threshold: a smaller false-positive budget, or your own value
mirto infer --method reflect --input t2.nii.gz --budget 5 --output results_b5
mirto infer --method reflect --input t2.nii.gz --threshold 3.0 --output results_t3

# call a volume anomalous only above 30 cm3, and a slice only above its share of them
mirto infer --method reflect --input t2.nii.gz --min-volume 30 --output results_v30

# only prepare the scans, to look at skull stripping and registration first
mirto preprocess --input-folder scans --output prepared

# fine-tune with LoRA on scans of healthy people, then run the new network
mirto finetune --method reflect --data healthy --output my_reflect --lora
mirto infer --method reflect --weights my_reflect --input t2.nii.gz --output results_mine

# everything about one method
mirto info reflect
```

The output folder must be new or empty, so that no earlier result is overwritten. All options: [command reference](docs/cli-reference.md).

## The nine methods

| Method | Name on the command line | Idea | Trained on | Looks at | Licence (code of the authors; weights) |
| --- | --- | --- | --- | --- | --- |
| REFLECT | `reflect` | Rectified flow | IXI T2, 1.5 T and 3 T | All slices with brain | None stated; CC BY-SA 4.0 |
| UCCD | `uccd` | Diffusion model with a contrastive encoder | IXI T2, 1.5 T and 3 T | Central 100 slices | None stated; CC BY-SA 4.0 |
| cDDPM | `cddpm` | Conditioned diffusion model | IXI T2, 1.5 T and 3 T | Central 100 slices | None stated; CC BY-SA 4.0 |
| AnomalyDINO | `anomalydino` | Nearest healthy patch in DINOv2 features | No training; memory bank from 50 IXI T2 scans | All slices | Apache-2.0; CC BY-SA 4.0 (DINOv2: Apache-2.0) |
| SCRD4AD | `scrd4ad` | Reverse distillation | IXI T2, 3 T | Central 60 % of the slices | "Academic research use"; CC BY-SA 4.0 |
| MAD-AD | `madad` | Masked diffusion model | IXI T2, 1.5 T | Middle 70 % of the slices | None stated; CC BY-SA 4.0 |
| Dinomaly2 | `dinomaly2` | Feature reconstruction with DINOv2 | MOOD T1; IXI T1 and T2, 3 T | All slices | Apache-2.0; research use only |
| IterMask3D | `itermask3d` | 3-D filling of a shrinking mask | IXI T2, 1.5 T and 3 T | Whole brain | MIT; CC BY-SA 4.0 |
| StRegA | `strega` | Autoencoder on tissue maps (FSL FAST) | MOOD T1; IXI T1 and T2, 1.5 T and 3 T | All slices | See [NOTICE](NOTICE); research use only, needs FSL |

"Slices" are the horizontal slices of the brain. Where a method does not look, its map is 0. One card per method:
[methods](docs/methods.md).

## Install it in Python

For people who want to change the code or use it from Python. Python 3.11 or later, on Linux.

```bash
git clone https://github.com/soumickmj/MIRTO.git
cd MIRTO
uv venv --python 3.12 && . .venv/bin/activate      # uv: https://docs.astral.sh/uv/
uv pip install ".[models]"
mirto weights fetch      # the weights of the nine methods, from Hugging Face
mirto upstream fetch     # the code of each method's authors, at the tested version (needs git)
mirto list
```

With another package manager, replace the two `uv` lines:

| | |
| --- | --- |
| pip | `python3 -m venv .venv && . .venv/bin/activate`<br>`pip install ".[models]"` |
| conda | `conda create -n mirto python=3.12 && conda activate mirto`<br>`pip install ".[models]"` |
| Poetry | `poetry install --extras models`<br>`eval "$(poetry env activate)"` |

Raw scans (not yet skull-stripped and registered) and StRegA also need [FSL](https://fsl.fmrib.ox.ac.uk/), installed separately,
with the variable `FSLDIR` set. FSL is for non-commercial use only. More: [install](docs/install.md).

## The evaluation protocol

The paper asks how much of a ranking of methods is decided by the evaluation rather than by the model. Its protocol:

1. **Gates.** Pass or fail conditions that must hold before a number is reported. The most important one checks that each map is
   registered to the reference.
2. **Diagnostics.** Tests without labels that catch maps which are flipped or shifted.
3. **Thresholds** chosen on validation scans only, with the false-positive volume that was actually reached on test scans.
4. **Multiverse analysis.** The same comparison repeated over many reasonable analysis choices, to see which conclusions hold.

The evaluator works on NumPy arrays and needs no model:

```python
import numpy as np
from mirto.evaluation import evaluator

reference = np.zeros((40, 64, 64), bool)          # your reference mask, in (z, x, y) order
reference[18:24, 20:30, 35:45] = True
score = np.where(reference, 2.0, 0.0)             # your anomaly map
score += np.random.default_rng(0).normal(0, 0.5, reference.shape)

print(evaluator.dice(score > 1.5, reference))
print(evaluator.auroc(reference.ravel(), score.ravel()),   # AUROC and AUPRC take flat arrays
      evaluator.auprc(reference.ravel(), score.ravel()))

# registration gate G1' for one subject: the method's own reference, mapped to the common grid
gate = evaluator.g1_prime(Tg=reference, C=reference)
print(gate["passed"], gate["dice_fov"], gate["cen_mm_fov"])
```

- [Evaluation in plain words](docs/evaluation.md)
- [Reporting checklist](docs/reporting-checklist.md)
- [Analysis scripts of the paper](experiments/paper/) and [how the nine methods were trained](experiments/training/)
- [Requirements](docs/requirements.md), [test](docs/testing.md), [train and fine-tune](docs/training.md)
- [Thresholds and calibration](docs/thresholds.md), [recommendations and limitations](docs/limitations.md)

## What is in this repository

| Folder | Content |
| --- | --- |
| `src/mirto/cli.py`, `menu.py`, `strega_cli.py` | The commands and the menu |
| `src/mirto/registry/` | One entry per method: input, training data, coverage, licence |
| `src/mirto/methods/` | One adapter per method, to the code of its authors |
| `src/mirto/core/` | Reading scans, preprocessing, calibration, geometry |
| `src/mirto/training.py` | Training, fine-tuning, conversion and calibration |
| `src/mirto/inference/` | Running the methods, one process each |
| `src/mirto/evaluation/` | Evaluator and multiverse analysis |
| `src/mirto/hub/` | Download of weights and of the authors' code |
| `src/mirto/data/` | Atlas, calibration tables, thresholds, pinned versions of the authors' code |
| `containers/` | Recipe of the container image |
| `experiments/` | Analysis scripts of the paper, training code and settings of the methods |
| `licences/` | Licence texts of FSL and of the SRI24 atlas |
| `docs/`, `tests/` | Documentation and tests |

## When something goes wrong

1. [Troubleshooting](docs/troubleshooting.md) lists the error messages with their causes.
2. Open an issue with the command and the full error. Do not attach scans, and remove names from paths.

To contribute, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

The code of this repository is Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). **Each method and its weights have their
own terms**, shown in the table above and by `mirto licences`. The containers include FSL, which is for non-commercial use only;
FSL counts paid services to others as commercial. So the containers as a whole are for non-commercial use. See
[licensing](docs/licensing.md).

## How to cite

Cite the MIRTO paper, and the paper of every method you use. [CITATION.cff](CITATION.cff) lists them all.

```bibtex
@misc{kafeehernashki2026mirto,
  title         = {MIRTO: a registration-gated, multiverse-tested evaluation protocol for unsupervised anomaly segmentation in brain MRI},
  author        = {Kafee Hernashki, Negin and Chatterjee, Soumick},
  year          = {2026},
  eprint        = {2610.02136},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2610.02136}
}
```
