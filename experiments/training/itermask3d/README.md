# IterMask3D

Upstream: https://github.com/ZiyunLiang/IterMask3D at commit `3082266aee078797ced8fac6ddb24628810ad279` (MIT according to its README).

## Setup

In a Python 3.11 environment of its own ([how to make one](../../../docs/training.md#the-other-methods)):

    bash setup.sh itermask3d          # the script is one folder up

This makes the folder `itermask3d` with the authors' code at the commit above, `changes.patch` and our preparation script, and installs the packages in `requirements.txt`.

`changes.patch`: distributed training, resume, optional Weights & Biases logging and `--weights` for fine-tuning in `train.py`; one argument in `dataloader.py` for newer MONAI versions. `tools/preprocess_itermask.py` is our preparation script; its high-pass function is taken from the upstream `dataloader.py`.

## Data and preprocessing

IXI T2, Guys and HH, 504 volumes (`../splits/ixi_t2_all.csv`), skull-stripped. Brain mask: non-zero voxels with holes filled. Volumes are resized to 192 x 192 x 192 (trilinear), scaled to the 1st and 99th percentiles inside the brain, and a Fourier high-pass copy (radius 15) is made.

    cd itermask3d
    python tools/preprocess_itermask.py --raw_dir ../healthy --out_root ../volumes --workers 16

## Command

    export ITM_OUTPUT_DIR=$PWD/../run WANDB_MODE=disabled
    torchrun --standalone --nproc_per_node=2 train.py --save_name IXI_all --train_modality image \
        --train_data_path ../volumes --train_batch_size 2 --epochs 200 --save_epoch 20 --lr 1e-3 --num_workers 2

`WANDB_MODE=disabled` is needed if you do not want logging. On one GPU, `python train.py` with the same options is enough.

**Fine-tuning:** add `--weights ../released/itermask3d/model.safetensors` and use `--lr 1e-4` with fewer epochs. Weights are written every `--save_epoch` epochs, so a shorter run needs a smaller value. For LoRA of rank 8, add `--lora 8` as well.

## Settings and checkpoint

200 epochs, batch 2 per GPU, learning rate 1e-3, checkpoint every 20 epochs. The last one is used (`IXI_all_Epoch_199.pth`, epochs counted from 0), with no selection.

Hardware: 2 x V100 (32 GB).
