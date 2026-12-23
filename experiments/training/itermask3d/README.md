# IterMask3D

Upstream: https://github.com/ZiyunLiang/IterMask3D at commit `3082266aee078797ced8fac6ddb24628810ad279` (MIT according to its README).

## Setup

    git clone https://github.com/ZiyunLiang/IterMask3D && cd IterMask3D
    git checkout 3082266aee078797ced8fac6ddb24628810ad279
    git apply <this folder>/changes.patch
    cp -r <this folder>/tools .

`changes.patch`: distributed training, resume and optional Weights & Biases logging in `train.py`; one argument in `dataloader.py` for newer MONAI versions. `tools/preprocess_itermask.py` is our preparation script; its high-pass function is taken from the upstream `dataloader.py`.

## Data and preprocessing

IXI T2, Guys and HH, 504 volumes (`../splits/ixi_t2_all.csv`), skull-stripped. Brain mask: non-zero voxels with holes filled. Volumes are resized to 192 x 192 x 192 (trilinear), scaled to the 1st and 99th percentiles inside the brain, and a Fourier high-pass copy (radius 15) is made.

    python tools/preprocess_itermask.py --raw_dir $IXI_T2 --out_root $DATA --workers 16

## Command

    export ITM_OUTPUT_DIR=$OUT WANDB_MODE=disabled
    torchrun --standalone --nproc_per_node=2 train.py --save_name IXI_all --train_modality image \
        --train_data_path $DATA --train_batch_size 2 --epochs 200 --save_epoch 20 --lr 1e-3 --num_workers 2

`WANDB_MODE=disabled` is needed if `wandb` is installed and you do not want logging.

## Settings and checkpoint

200 epochs, batch 2 per GPU, learning rate 1e-3, checkpoint every 20 epochs. The last one is used (`IXI_all_Epoch_199.pth`, epochs counted from 0), with no selection.

Hardware: 2 x V100 (32 GB). Total time: not recorded.
