# Train and fine-tune

The released weights are ready to use. With scans of healthy people of your own you can

| | Command | What changes |
| --- | --- | --- |
| Fine-tune | `mirto finetune` | The released weights are trained further, all of them |
| Fine-tune with LoRA | `mirto finetune --lora` | The released weights stay fixed; a small addition of low rank is trained and then added to them |
| Train | `mirto train` | A new network is trained from the start |

All nine methods can be trained in the [container](#in-the-container), with nothing to install. In a
[Python installation](#in-python), StRegA works in the same way; the other methods need the packages of their authors.

## In the container

You need an NVIDIA GPU (for AnomalyDINO a CPU is enough) and a folder with T2 scans of healthy people: raw scans as NIfTI or DICOM, at least four, in the form described
in [input data](input-data.md). The image holds the training code, its packages, the released weights and all fixed networks.
It needs no network connection.

A short name for the start line saves typing. Below, `healthy` is a folder in the current folder:

```bash
mirto() { apptainer run --nv --bind $PWD:/work --pwd /work mirto-0.3.0.sif "$@"; }
```

### Fine-tune

```bash
mirto finetune --method madad --data healthy --output my_madad                     # all weights
mirto finetune --method madad --data healthy --output my_madad_lora --lora         # LoRA of rank 8
mirto finetune --method madad --data healthy --output my_madad_lora16 --lora 16    # LoRA of rank 16
```

`--weights FOLDER` starts from a network of your own instead of the released one.

### Train

```bash
mirto train --method madad --data healthy --output my_madad_new
```

### Run your network

```bash
mirto infer --method madad --weights my_madad --input t2.nii.gz --output results
```

The [results](results.md) have the same form as with the released weights, and can be [tested](testing.md) in the same way.

### What the commands do

1. A tenth of the scans is set aside for the calibration.
2. The brain is extracted from the other scans (HD-BET). With `--preprocessed` this is skipped: the scans are then skull-stripped and in SRI24
   space, as BraTS scans are.
3. The training code of the authors runs, with the settings below.
4. The result is converted to the form of the released weights. An addition trained with LoRA is added to the weights here, so the network is
   used like any other.
5. The scans set aside are run, which gives the calibration table and the thresholds.

If the training is interrupted, start the same command again. It goes on after the last finished step. Within a step, REFLECT, MAD-AD, Dinomaly2,
IterMask3D and StRegA go on from their last checkpoint; UCCD, cDDPM and SCRD4AD begin the step again.

### Settings

| Method | Length of training | of fine-tuning | `--batch` | `--rate` for training | for fine-tuning |
| --- | --- | --- | --- | --- | --- |
| `reflect` | 200 epochs, then 50 for the second stage | 20, then 5 | 96 | 1e-4 | 1e-5 |
| `uccd` | 1200 epochs for the encoder, then 1200 | 120 | 32 (encoder: four times as many) | 1e-4 | 1e-5 |
| `cddpm` | 1600 epochs | 160 | 32 | 1e-4 | 1e-5 |
| `scrd4ad` | 40,000 iterations | 4,000 | 16 | 1e-3 | 1e-4 |
| `madad` | 200 epochs | 20 | 48 | 1.4e-4 | 1e-5 |
| `dinomaly2` | 40,000 iterations | 4,000 | 32 | 2e-3 | 2e-4 |
| `itermask3d` | 200 epochs | 20 | 2 volumes | 1e-3 | 1e-4 |
| `strega` | 100 epochs | 10 | 64 | 1e-4 | 1e-5 |
| `anomalydino` | none | none | | | |

`--epochs` changes the length, for SCRD4AD and Dinomaly2 `--iterations`. Lower `--batch` if the GPU memory is full. UCCD and cDDPM take one slice of
each scan per step, so their batch is never larger than the number of training scans.

AnomalyDINO has a memory bank in place of a trained network. `train` builds a new one from up to 50 of your scans; `finetune` adds the patches of your scans
to the released one. LoRA does not apply.

LoRA ([Hu et al.](https://arxiv.org/abs/2106.09685)) is used on the linear and convolution layers of the trained part of each network. The fixed
networks (Medical-VAE, DINOv2) stay as they are in every case. Layers that keep running statistics of their input (batch normalisation) go on updating them, also with LoRA.

### Output

```text
my_madad/
  model.safetensors     the weights
  madad.npz             calibration table
  thresholds.json       thresholds
  training/             prepared scans, code, checkpoints and log.txt; can be deleted afterwards
```

### Calibrate again

The calibration turns the map into standard deviations from healthy tissue and sets the thresholds. To repeat it with more scans of healthy people that were
not used for training (20 or more are recommended):

```bash
mirto calibrate --method madad --weights my_madad --data more_healthy
```

The released networks can be calibrated in the same way, see [calibrate on your dataset](thresholds.md#calibrate-on-your-dataset).

### With the menu

Start the image without a command and choose *Fine-tune a method*, *Train a method from the start* or *Run a network that was trained here*.

## In Python

StRegA trains in the [Python installation](install.md) with the commands above, after
`mirto weights fetch --method strega` and `mirto upstream fetch --method strega`.

The training code of the other eight belongs to the authors of each method. MIRTO adds the changes, scripts and settings, one folder per method in
[experiments/training](https://github.com/soumickmj/MIRTO/tree/HEAD/experiments/training). You need an NVIDIA GPU, git and a Python environment for each method.

### 1. Prepare the scans

Training scans are skull-stripped `.nii.gz` files. In the environment of MIRTO:

```bash
export MIRTO=/path/to/MIRTO                             # your clone of the MIRTO repository
python $MIRTO/experiments/training/skull_strip.py --input healthy_raw --output healthy
```

### 2. Set the method up

Make an environment with Python 3.11, with [uv](https://docs.astral.sh/uv/getting-started/installation/) (recommended):

```bash
mkdir train_madad && cd train_madad
uv venv --python 3.11 && . .venv/bin/activate
```

With another package manager, replace the last line:

| | |
| --- | --- |
| pip | `python3.11 -m venv .venv && . .venv/bin/activate` |
| conda | `conda create -n train_madad python=3.11 pip && conda activate train_madad` |
| Poetry | `poetry init --no-interaction --python "~3.11" && eval "$(poetry env activate)"` |

One command fetches the code of the authors at the tested version, adds our changes and scripts, and installs
the packages into the active environment. It is the same for every package manager:

```bash
bash $MIRTO/experiments/training/setup.sh madad         # or: reflect uccd cddpm anomalydino scrd4ad dinomaly2 itermask3d
```

### 3. Train

The commands below expect the skull-stripped scans of healthy people as `.nii.gz` files in `healthy`, next to the new folder
of the method. They run on one GPU. If the GPU memory is full, lower the batch size.

UCCD and cDDPM take one slice of each scan per step and drop incomplete batches. With fewer training scans than the batch size (128 for the
encoder of UCCD, 32 otherwise), set a smaller one: `datamodule.cfg.batch_size=8`.

REFLECT, a flow in two stages on a fixed autoencoder:

```bash
cd reflect
python prepare_nifti_slices.py --raw-dir ../healthy --cache-dir ../slices
torchrun --standalone --nproc_per_node=1 train_REFLECT.py --dataset NIFTI --cache-dir ../slices \
    --dtd-dir assets --modality T2 --no-wandb
torchrun --standalone --nproc_per_node=1 train_REFLECT-2.py --dtd-dir assets --no-wandb \
    --REFLECT-1-path ./REFLECT_NIFTI_UNet_L_T2_256_kl_f8/000-UNet_L-T2/checkpoints/last.pt
```

UCCD, first the encoder, then the diffusion model:

```bash
python $MIRTO/experiments/training/make_splits.py uccd --healthy healthy --data data
export DATA_DIR=$PWD/data LOG_DIR=$PWD WANDB_MODE=disabled
cd uccd
python run.py experiment=encoder_T2_IXI_all trainer.max_epochs=1200 datamodule.cfg.batch_size=128
python run.py experiment=cDDPM_T2_IXI_all model.cfg.encoder_path=$LOG_DIR/logs/runs/Encoder_T2_IXI_all/<folder of the run>
```

cDDPM, encoder and diffusion model together:

```bash
python $MIRTO/experiments/training/make_splits.py cddpm --healthy healthy --data data
export DATA_DIR=$PWD/data LOG_DIR=$PWD WANDB_MODE=disabled
cd cddpm
python run.py experiment=cDDPM/cDDPM_IXI_3T_15T_T2 trainer.devices=1 trainer.strategy=auto
```

AnomalyDINO, no training: a memory bank is built from healthy scans:

```bash
cd anomalydino
python run_brain_anomalydino.py --mode build_membank --model_name dinov2_vits14 --resolution 256 --device cuda:0 \
    --train_raw ../healthy --n_ref_volumes 50 --slice_stride 2 --central_fraction 0.8 --membank_path ../membank.faiss --no_wandb
```

SCRD4AD, the decoder of a teacher and student pair:

```bash
cd scrd4ad
python train_nifti.py --nifti-dirs ../healthy --output ../run
```

MAD-AD, a masked diffusion model on a fixed autoencoder:

```bash
cd madad
torchrun --standalone --nproc_per_node=1 train-MAD-AD.py --model UNet_L --nifti-dir ../healthy --modality T2 \
    --image-size 256 --epochs 200 --global-batch-size 48 --lr 1.4e-4 --warmup-epochs 7 --augmentation True
```

Dinomaly2, a decoder on fixed DINOv2 features:

```bash
cd dinomaly2
python dinomaly_brain.py --data_path ../healthy --save_dir ../run --save_name mine --total_iters 40000 --batch_size 32 --no_wandb
```

IterMask3D, a 3-D network:

```bash
cd itermask3d
python tools/preprocess_itermask.py --raw_dir ../healthy --out_root ../volumes --workers 8
export ITM_OUTPUT_DIR=$PWD/../run WANDB_MODE=disabled
python train.py --save_name mine --train_modality image --train_data_path ../volumes --train_batch_size 2 --epochs 200 --lr 1e-3
```

The settings of the released weights, with data, splits, GPUs and run times, are in the README of each method:
[reflect](https://github.com/soumickmj/MIRTO/tree/HEAD/experiments/training/reflect), [uccd](https://github.com/soumickmj/MIRTO/tree/HEAD/experiments/training/uccd), [cddpm](https://github.com/soumickmj/MIRTO/tree/HEAD/experiments/training/cddpm),
[anomalydino](https://github.com/soumickmj/MIRTO/tree/HEAD/experiments/training/anomalydino), [scrd4ad](https://github.com/soumickmj/MIRTO/tree/HEAD/experiments/training/scrd4ad), [madad](https://github.com/soumickmj/MIRTO/tree/HEAD/experiments/training/madad),
[dinomaly2](https://github.com/soumickmj/MIRTO/tree/HEAD/experiments/training/dinomaly2), [itermask3d](https://github.com/soumickmj/MIRTO/tree/HEAD/experiments/training/itermask3d).

### 4. Fine-tune

Fetch the released weights into the same folder, in a terminal where the environment of MIRTO is active:

```bash
mirto weights fetch --method madad --folder released
```

Then add to the training command, usually with fewer epochs or iterations:

| Method | Add |
| --- | --- |
| REFLECT | To the first `torchrun` command: `--weights ../released/reflect/model.safetensors --lr 1e-5`. Then run the second as usual |
| UCCD | To the second command, in place of `model.cfg.encoder_path`: `model.cfg.pretrained_encoder=False +weights=$PWD/../released/uccd/model.safetensors datamodule.cfg.lr=1e-5`. The first is not needed: the file holds the encoder |
| cDDPM | `+weights=$PWD/../released/cddpm/model.safetensors datamodule.cfg.lr=1e-5` |
| AnomalyDINO | `--extend ../released/anomalydino/model.safetensors` adds the patches of your scans to the released memory bank |
| SCRD4AD | `--weights ../released/scrd4ad/model.safetensors --lr 1e-4` |
| MAD-AD | `--weights ../released/madad/model.safetensors`, and `--lr 1e-5` in place of the other rate. The result is written every 10 epochs; with fewer, add `--ckpt-every 1` |
| Dinomaly2 | `--weights ../released/dinomaly2/model.safetensors --lr_scale 0.1` |
| IterMask3D | `--weights ../released/itermask3d/model.safetensors`, and `--lr 1e-4` in place of the other rate. The result is written every 20 epochs; with fewer, add `--save_epoch 1` |

**LoRA:** add `--lora 8` as well (UCCD and cDDPM: `+lora=8`). For REFLECT add it to both `torchrun` commands. The number is the rank. The checkpoints
hold the sum of the released weights and the addition, under the usual names.

### 5. Convert, calibrate and run

These steps run in the environment of MIRTO:

```bash
mirto convert --method madad --checkpoint RESULT --output my_madad
mirto weights fetch --method madad && mirto upstream fetch --method madad     # also brings the fixed networks
mirto calibrate --method madad --weights my_madad --data more_healthy
mirto infer --method madad --weights my_madad --input t2.nii.gz --output results
```

`RESULT` is the file that the training wrote:

| Method | Result of the training |
| --- | --- |
| REFLECT | `reflect/REFLECT-2_NIFTI_UNet_L_T2_256_kl_f8/000-UNet_L-T2/checkpoints/last.pt` |
| UCCD, cDDPM | `logs/runs/<name>/<folder of the run>/checkpoints/last_fold-1.ckpt`; for UCCD that of the diffusion model |
| SCRD4AD | `run/final_model.pth` |
| MAD-AD | `madad/MAD-AD_T2_UNet_L/000-UNet_L/checkpoints/best_mse.pt` |
| Dinomaly2 | `run/mine/model_final.pth` |
| IterMask3D | `run/mine_Epoch_199.pth`: the file with the highest number |
| AnomalyDINO | `membank.safetensors` |
