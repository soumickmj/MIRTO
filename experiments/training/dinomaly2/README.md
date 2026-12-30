# Dinomaly2

Upstream: https://github.com/guojiajeremy/Dinomaly2 at commit `1745c613a7079117798fdba42c6664d9f45820ce` (Apache-2.0 according to its README).

Upstream files are unchanged, so there is no patch.

## Setup

In a Python 3.11 environment of its own ([how to make one](../../../docs/training.md#the-other-methods)):

    bash setup.sh dinomaly2          # the script is one folder up

This makes the folder `dinomaly2` with the authors' code and our scripts at the commit above, and installs the packages in `requirements.txt`.

`dinomaly_brain.py` is our entry point; part of it follows the upstream `dinomaly_2D.py` (Apache-2.0). The DINOv2 weights (ViT-S/14 with registers) are downloaded when training starts.

## Data and preprocessing

1,168 volumes: 798 MOOD T1, 185 IXI HH T1 and 185 IXI HH T2 (T1 and T2 of the same 185 subjects, ids in `../splits/ixi_t2_hh_3t.csv`), IXI skull-stripped. Axial slices with a foreground fraction above 0.01 (184,041 slices), each clipped to the 0.5 and 99.5 percentiles of its non-zero voxels, resized to 280, repeated to three channels and normalised with the ImageNet statistics. `--data_path` is a folder of `.nii.gz` volumes, or one that holds them in `raw/`.

## Command

    cd dinomaly2
    python dinomaly_brain.py --data_path ../healthy \
        --save_dir ../run --save_name dinomaly2_brain_MOOD_IXI_3T_T1T2 \
        --backbone dinov2reg_vit_small_14 --image_size 280 --crop_size 280 --total_iters 40000 \
        --batch_size 32 --num_workers 8 --ckpt_interval 1000 --no_wandb

**Fine-tuning:** add `--weights ../released/dinomaly2/model.safetensors --lr_scale 0.1` and a smaller number of `--total_iters`. For LoRA of rank 8, add `--lora 8` as well.

## Settings and checkpoint

40,000 iterations, batch 32, dropout 0.4, `la` 1, `lc` 2, `ll` 1, `ll_ratio` 0.9, `ll_factor` 0.1, `cr` 1, `lr_decay_ratio` 1.0. The final model (`model_final.pth`) is used.

Hardware: 1 x V100 from iteration 12,000 on.
