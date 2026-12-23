# MAD-AD

Upstream: https://github.com/farzad-bz/MAD-AD at commit `df05cd070100e83c07e3b433e263ebdd4bbe1175`.

## Setup

    git clone https://github.com/farzad-bz/MAD-AD && cd MAD-AD
    git checkout df05cd070100e83c07e3b433e263ebdd4bbe1175
    git apply <this folder>/changes.patch
    cp <this folder>/NiftiDataLoader_v2.py .

`changes.patch` adds the NIfTI loader, distributed sampling, resume and optional Weights & Biases logging to `train-MAD-AD.py`, and `wandb` to the requirements. Logging is off unless `--wandb-entity` is given. The Medical-VAE weights are fetched from Hugging Face (`farzadbz/Medical-VAE`).

Packages: the authors' `requirements.txt` asks for two versions of `kornia` at once (keep one), and its `taming-transformers` lacks a class that the Medical-VAE needs; install `taming-transformers-rom1504==0.0.6` instead. With PyTorch 2.6 or newer, also set `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`.

## Data and preprocessing

IXI T2, Guys (1.5 T), 319 volumes, skull-stripped (see `../README.md`). The loader splits them 90/10 by volume (NumPy seed 42): 287 for training and 32 for validation (`../splits/madad_ixi_t2_guys.csv`). It uses axial slices from 15 % to 85 % of the volume, clips each slice to the 1st and 99th percentiles of its non-zero voxels, resizes to 256 and scales to [-1, 1]. Augmentation: rotation up to 5 degrees, shifts up to 8 pixels, brightness and contrast up to 0.1. This gives 25,364 training and 2,812 validation slices.

Folder expected by the loader: `$DATASETS_BASE/T2_only/IXI_15T/raw/*.nii.gz`.

## Command

    DATASETS_BASE=$DATA torchrun --standalone --nproc_per_node=4 train-MAD-AD.py --model UNet_L \
        --dataset IXI_15T --image-size 256 --epochs 200 --global-batch-size 192 --lr 1.4e-4 \
        --warmup-epochs 7 --augmentation True --ckpt-every 10 --log-every 50 --num-workers 8

## Checkpoint

`checkpoints/best_mse.pt`: lowest validation MSE, evaluated every 10 epochs on the 32 validation volumes.

Hardware and time: 4 x V100, about 11 hours (26,600 steps).

The script here is the version after training; an exact copy from the time of training was not kept.
