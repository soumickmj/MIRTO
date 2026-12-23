# Train and fine-tune

The released weights are ready to use; training is needed only for weights of your own. All methods learn from scans of healthy people.

The training code belongs to the authors of each method. MIRTO adds the changes, scripts and settings that were used for the released
weights, one folder per method in [experiments/training](https://github.com/soumickmj/MIRTO/tree/HEAD/experiments/training). StRegA has a command of its own.

## 1. Prepare the scans

Training scans are skull-stripped `.nii.gz` files. A script makes them from raw scans, in MIRTO [installed in Python](install.md) or in the
container image:

```bash
cp $MIRTO/experiments/training/skull_strip.py .         # $MIRTO: your clone of the MIRTO repository
python skull_strip.py --input healthy_raw --output healthy

# the same with the image
apptainer exec --nv --bind $PWD:/work --pwd /work mirto-0.2.0.sif python skull_strip.py --input healthy_raw --output healthy
```

The brain masks of UCCD and cDDPM and the tissue maps of StRegA are made by the commands
below. Intensity scaling and slice selection are done by the scripts of each method.
The [splits](https://github.com/soumickmj/MIRTO/tree/HEAD/experiments/training/splits) list the IXI subjects behind the released weights.

## 2. Train

### StRegA

```bash
mirto upstream fetch --method strega
strega train --data healthy_raw --output network
```

`strega train` prepares raw scans, trains and calibrates; `strega infer --weights network` runs the result. The
[StRegA manual](https://github.com/soumickmj/StRegA/blob/HEAD/docs/train.md) describes it in full.

### The other methods

Training these eight needs an NVIDIA GPU, git and a Python environment. Each method has other packages, so give each one a folder and an
environment of its own.

**1. Make the environment.** Python 3.11, with [uv](https://docs.astral.sh/uv/getting-started/installation/) (recommended):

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

**2. Set the method up.** One command fetches the code of the authors at the tested version, adds our changes and scripts, and installs
the packages into the active environment. It is the same for every package manager:

```bash
export MIRTO=/path/to/MIRTO                             # your clone of the MIRTO repository
bash $MIRTO/experiments/training/setup.sh madad         # or: reflect uccd cddpm anomalydino scrd4ad dinomaly2 itermask3d
```

**3. Train.** The commands below expect the skull-stripped scans of healthy people as `.nii.gz` files in `healthy`, next to the new folder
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

## 3. Fine-tune

Fine-tuning starts from the released weights in place of random ones, with a lower learning rate. Set the method up as above. Then get the
released weights into the same folder, in one of two ways:

```bash
# with MIRTO installed in Python: in a terminal where the environment of MIRTO is active
mirto weights fetch --method madad --folder released

# or from the container image, for all methods at once
apptainer exec --bind $PWD:/work --pwd /work mirto-0.2.0.sif cp -r /opt/mirto/weights released
```

Then add to the training command, usually with fewer epochs or iterations:

| Method | Add |
| --- | --- |
| REFLECT | To the first `torchrun` command: `--weights ../released/reflect/model.safetensors --lr 1e-5`. Then run the second as usual |
| UCCD | To the second command, in place of `model.cfg.encoder_path`: `model.cfg.pretrained_encoder=False +weights=$PWD/../released/uccd/model.safetensors datamodule.cfg.lr=1e-5`. The first is not needed: the file holds the encoder |
| cDDPM | `+weights=$PWD/../released/cddpm/model.safetensors datamodule.cfg.lr=1e-5` |
| AnomalyDINO | Nothing. A new memory bank from your scans is all it needs |
| SCRD4AD | `--weights ../released/scrd4ad/model.safetensors --lr 1e-4` |
| MAD-AD | `--weights ../released/madad/model.safetensors`, and `--lr 1e-5` in place of the other rate. The result is written every 10 epochs; with fewer, add `--ckpt-every 1` |
| Dinomaly2 | `--weights ../released/dinomaly2/model.safetensors --lr_scale 0.1` |
| IterMask3D | `--weights ../released/itermask3d/model.safetensors`, and `--lr 1e-4` in place of the other rate. The result is written every 20 epochs; with fewer, add `--save_epoch 1` |
| StRegA | See [fine-tune](https://github.com/soumickmj/StRegA/blob/HEAD/docs/fine-tune.md) in the StRegA manual |

## 4. Calibrate and run

This step runs in [MIRTO](install.md) itself, not in the environment of the training. The container image works too: nothing has to be
installed then.

**1. Copy the released folder** of the method. It also brings the fixed networks that REFLECT, MAD-AD and AnomalyDINO use.

With MIRTO installed in Python:

```bash
cp $MIRTO/experiments/training/own_weights.py .
mirto weights fetch --method madad --folder my_weights
mirto upstream fetch --method madad
```

With the image, which holds the weights and the code of the authors already; the second line opens a shell in it, for all steps that follow:

```bash
cp $MIRTO/experiments/training/own_weights.py .
apptainer exec --nv --bind $PWD:/work --pwd /work mirto-0.2.0.sif bash
mkdir my_weights && cp -r /opt/mirto/weights/{madad,backbones} my_weights/
```

**2. Replace the weights** in it by yours:

```bash
python -c "from pathlib import Path; from mirto.methods import madad; madad.convert(Path('RESULT'), Path('my_weights/madad'))"
```

Write the name of your method in place of `madad` (three times), and the result of the training in place of `RESULT`:

| Method | Result of the training |
| --- | --- |
| REFLECT | `reflect/REFLECT-2_NIFTI_UNet_L_T2_256_kl_f8/000-UNet_L-T2/checkpoints/last.pt` |
| UCCD, cDDPM | `logs/runs/<name>/<folder of the run>/checkpoints/last_fold-1.ckpt`; for UCCD that of the diffusion model |
| SCRD4AD | `run/final_model.pth` |
| MAD-AD | `madad/MAD-AD_T2_UNet_L/000-UNet_L/checkpoints/best_mse.pt` |
| Dinomaly2 | `run/mine/model_final.pth` |
| IterMask3D | `run/mine_Epoch_199.pth`: the file with the highest number |
| AnomalyDINO | No conversion: `cp membank.safetensors my_weights/anomalydino/model.safetensors` |

**3. Calibrate and run.** The thresholds that come with MIRTO belong to the released weights. New weights need their own, from healthy scans that
were not used for training. Then run the method on your scans.

```bash
export MIRTO_WEIGHTS=my_weights
python own_weights.py calibrate --method madad --input-folder healthy_raw --output calibration
python own_weights.py infer --method madad --input-folder scans --output results
```

Add `--preprocessed` for scans that are already skull-stripped and in SRI24 space.

The [results](results.md) have the same form as with `mirto infer`, and can be [tested](testing.md) in the same way.
