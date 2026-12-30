# cDDPM

Upstream: https://github.com/FinnBehrendt/Conditioned-Diffusion-Models-UAD at commit `c5904a71ffd76900a0fd05da9d8a571fbeb2a146`.

## Setup

In a Python 3.11 environment of its own ([how to make one](../../../docs/training.md#the-other-methods)):

    bash setup.sh cddpm          # the script is one folder up

This makes the folder `cddpm` with the authors' code at the commit above, `changes.patch` and our configuration files, and installs the packages in `requirements.txt`.

`changes.patch`: PyTorch Lightning 2 compatibility, the data module `IXI_3T_15T_T2`, environment variables before `pc_environment.env`, and `+weights=` for fine-tuning in `src/train.py`.

## Data and preprocessing

IXI T2, HH and Guys, 504 volumes, skull-stripped (see `../README.md`). Split: 361 training, 92 validation, 51 healthy volumes held out (`../splits/cddpm_ixi_t2.csv`). Masks are the FSL FAST segmentation above zero. No registration to an atlas was applied, unlike the upstream preparation scripts.

`../make_splits.py` makes the layout below, the masks (voxels above zero) and the tables from a folder of skull-stripped scans of your own.

For the released weights, `scripts/prepare_all_datasets.py` shows how volumes were linked and masks made (environment variables `BASE_DATASETS`, `OUTPUT_BASE`). The split file holds the ids. Layout expected:

    $DATA_DIR/IXI_3T_15T_T2/Data/splits/IXI_3T_15T_T2_{train_fold0,val_fold0,test}.csv
    $DATA_DIR/IXI_3T_15T_T2/Data/Train/...

CSV columns: `img_name,img_path,mask_path,seg_path,age,label`; paths are relative to `$DATA_DIR/IXI_3T_15T_T2/Data`.

## Command

    python $MIRTO/experiments/training/make_splits.py cddpm --healthy healthy --data data
    export DATA_DIR=$PWD/data LOG_DIR=$PWD WANDB_MODE=disabled
    cd cddpm
    python run.py experiment=cDDPM/cDDPM_IXI_3T_15T_T2

On one GPU, add `trainer.devices=1 trainer.strategy=auto`. The batch (`datamodule.cfg.batch_size`, 32) must not be larger than the number of training scans on each GPU: each scan gives one slice per step, and incomplete batches are dropped.

**Fine-tuning:** add `+weights=$PWD/../released/cddpm/model.safetensors datamodule.cfg.lr=1e-5`. For LoRA of rank 8, add `+lora=8` as well.

`test_after_training` is on by default, but neither test set named in the data module config is in the list of the patched `src/train.py`, so both are skipped.

## Settings and checkpoint

ResNet-18 condition encoder trained together with the diffusion model (no pretraining), `imageDim: [192, 192, 100]`, `rescaleFactor: 2`, batch 32, learning rate 1e-4, 1600 epochs, 32-bit precision, seed 3141, one fold, prediction of x0, L1 loss, simplex noise, 500 test time steps.

Released file: `last_fold-1.ckpt` (the last epoch).

Hardware and time: 4 x V100 (DDP), about 2 hours.
