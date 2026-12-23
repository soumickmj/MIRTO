# REFLECT

Upstream: https://github.com/farzad-bz/REFLECT at commit `6e05909e42390fedbaadc57a472c8e4a07f946d2`.

## Setup

In a Python 3.11 environment of its own:

    bash setup.sh reflect          # the script is one folder up

This makes the folder `reflect` with the authors' code at the commit above, `changes.patch` and our scripts, installs the packages in `requirements.txt`, and downloads the texture file of the authors (`dtd_embeddings_medical_kl_f8.npy`) into `reflect/assets`. The autoencoder (Hugging Face, `farzadbz/Medical-VAE`) is downloaded when training starts.

- `changes.patch` changes `train_REFLECT.py` and `train_REFLECT-2.py`: NIfTI slices as a data set, resuming, `--weights` for fine-tuning, and a checkpoint after the last epoch.
- `prepare_nifti_slices.py` cuts the scans into slices.
- `NiftiDataLoader.py` feeds the slices to the authors' data set class, which makes the synthetic anomalies.

## Data and preprocessing

A folder of skull-stripped `.nii.gz` scans. Each volume is divided by its 99th percentile; axial slices with a foreground fraction of at least 0.01 are kept, padded to a square and resized to 256.

The released weights: IXI T2, Guys and HH, 504 volumes (`../splits/ixi_t2_all.csv`, see `../README.md`), 51,808 slices.

## Commands

    cd reflect
    python prepare_nifti_slices.py --raw-dir ../healthy --cache-dir ../slices

    torchrun --standalone --nproc_per_node=1 train_REFLECT.py --dataset NIFTI --cache-dir ../slices \
        --dtd-dir assets --modality T2 --global-batch-size 96 --num-workers 8 --epochs 200 --no-wandb

    torchrun --standalone --nproc_per_node=1 train_REFLECT-2.py --dtd-dir assets \
        --REFLECT-1-path ./REFLECT_NIFTI_UNet_L_T2_256_kl_f8/000-UNet_L-T2/checkpoints/last.pt \
        --global-batch-size 96 --num-workers 8 --epochs 50 --backward-steps 5 --no-wandb

The result is `REFLECT-2_NIFTI_UNet_L_T2_256_kl_f8/000-UNet_L-T2/checkpoints/last.pt`. `--nproc_per_node` is the number of GPUs, over which the batch is divided; use a smaller `--global-batch-size` if the memory is not enough. The data set needs at least one full batch of slices.

**Fine-tuning:** add `--weights released/reflect/model.safetensors --lr 1e-5` to the first `torchrun` command, with fewer epochs, then run the second one as above.

## Settings and checkpoint

| | Stage 1 | Stage 2 |
|---|---|---|
| Epochs | 200 | 50 |
| Learning rate | 1e-4, 5 warm-up epochs | 1e-5, no warm-up |
| Global batch | 96 | 96 |
| Seed | 10 | 10 |
| Augmentation, max. synthetic objects | on, 4 | on, 4 |
| Checkpoint interval | 10 epochs | 10 epochs |

The released weights come from a version of the scripts that wrote `last.pt` every 10 epochs only, so the files used hold the state after 191 epochs (stage 1) and after 41 epochs (stage 2), not after the final epoch. The released model is the stage 2 checkpoint.

`NiftiDataLoader.py` and `prepare_nifti_slices.py` were rewritten for this repository and give the same slices as the versions used for the released weights. One default differs: the array axes are turned to `RPS`, the order that `mirto` shows the network. The released weights were trained in `RAS` order (`--orientation RAS`).

Hardware: 2 x V100. Stage 1 ran from 16 to 18 June 2026, stage 2 from 18 to 19 June; exact run times were not recorded.
