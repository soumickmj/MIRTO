# StRegA

Upstream: https://github.com/soumickmj/StRegA at commit `1ae7487d6ecc3d221df0b9afa9b5f5f2911c678b` (no licence file).

The model and loss code are used unchanged, so there is no patch. Training uses our own entry point instead of the upstream `train.py`.

## Setup

    git clone https://github.com/soumickmj/StRegA && cd StRegA
    git checkout 1ae7487d6ecc3d221df0b9afa9b5f5f2911c678b
    cp -r <this folder>/scripts .

## Data and preprocessing

1,809 volumes of FSL FAST tissue maps (labels 0 to 3): 798 MOOD, 507 IXI T1 and 504 IXI T2. The counts match all Guys and HH volumes of IXI; the exact list was not stored in the training file. IXI volumes were skull-stripped first (see `../README.md`). Put the segmentations in one folder `$SEG` and convert them to one HDF5 file:

    python scripts/prepare_h5_for_strega.py --input-dir $SEG --output-h5 $OUT/mood_ixi_seg.h5 \
        --pattern "*seg*.nii.gz" --compression 4

During training, 256 x 256 slices are sampled at random with TorchIO and each slice is scaled as `(x - min) / (max + 1e-8)`.

## Command

    python scripts/run_training.py --data_path $OUT/mood_ixi_seg.h5 --save_path $OUT/checkpoints \
        --train_id strega_mood_ixi_all --num_epochs 100 --batch_size 256 --lr 1e-4 --ce_factor 0.5 \
        --beta 0.01 --val_split 0.1 --patches_per_volume 64 --queue_length 1024 \
        --max_iters_per_epoch 2000 --num_workers 8 --seed 42

## Settings and checkpoint

Feature maps 16, 64, 256, 1024 and latent size 1024 (defaults), 1,629 training and 180 validation volumes. The released file is the checkpoint with the lowest validation loss (epoch 94 of 100, counted from 0; loss 0.0299).

Hardware and time: 1 x V100, about 900 seconds per epoch (about 25 hours).
