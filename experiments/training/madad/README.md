# MAD-AD

Upstream: https://github.com/farzad-bz/MAD-AD at commit `df05cd070100e83c07e3b433e263ebdd4bbe1175`.

## Setup

In a Python 3.11 environment of its own ([how to make one](../../../docs/training.md#the-other-methods)):

    bash setup.sh madad          # the script is one folder up

This makes the folder `madad` with the authors' code at the commit above, `changes.patch` and our loader, and installs the packages in `requirements.txt`.

`changes.patch` adds the NIfTI loader, distributed sampling, resume optional Weights & Biases logging, `--nifti-dir` for a folder of scans of your own, and `--weights` for fine-tuning to `train-MAD-AD.py`. Logging is off unless `--wandb-entity` is given. The Medical-VAE weights are fetched from Hugging Face (`farzadbz/Medical-VAE`).

The package list is ours: the authors' own asks for two versions of `kornia` at once, and its `taming-transformers` lacks a class that the Medical-VAE needs.

## Data and preprocessing

IXI T2, Guys (1.5 T), 319 volumes, skull-stripped (see `../README.md`). The loader splits them 90/10 by volume (NumPy seed 42): 287 for training and 32 for validation (`../splits/madad_ixi_t2_guys.csv`). It uses axial slices from 15 % to 85 % of the volume, clips each slice to the 1st and 99th percentiles of its non-zero voxels, resizes to 256 and scales to [-1, 1]. Augmentation: rotation up to 5 degrees, shifts up to 8 pixels, brightness and contrast up to 0.1. This gives 25,364 training and 2,812 validation slices.

`--nifti-dir` takes a folder of skull-stripped `.nii.gz` scans. The released weights were trained with `--dataset IXI_15T`, which reads `$DATASETS_BASE/T2_only/IXI_15T/raw/*.nii.gz`.

## Command

    cd madad
    torchrun --standalone --nproc_per_node=4 train-MAD-AD.py --model UNet_L \
        --nifti-dir ../healthy --modality T2 --image-size 256 --epochs 200 --global-batch-size 192 --lr 1.4e-4 \
        --warmup-epochs 7 --augmentation True --ckpt-every 10 --log-every 50 --num-workers 8

`--nproc_per_node` is the number of GPUs, over which the batch is divided.

**Fine-tuning:** add `--weights ../released/madad/model.safetensors` and use `--lr 1e-5` with fewer epochs. Checkpoints are written every `--ckpt-every` epochs (10), so a shorter run needs a smaller value. For LoRA of rank 8, add `--lora 8` as well.

## Checkpoint

`checkpoints/best_mse.pt`: lowest validation MSE, evaluated every 10 epochs on the 32 validation volumes.

Hardware and time: 4 x V100, about 11 hours (26,600 steps).
