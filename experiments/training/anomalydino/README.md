# AnomalyDINO

Upstream: https://github.com/dammsi/AnomalyDINO at commit `b9d1c2648e3a5247437d4d953d907a8f3d994457` (Apache-2.0).

There is no training: a memory bank of DINOv2 features is built from healthy slices. Upstream files are unchanged, so there is no patch.

## Setup

    git clone https://github.com/dammsi/AnomalyDINO && cd AnomalyDINO
    git checkout b9d1c2648e3a5247437d4d953d907a8f3d994457
    cp -r <this folder>/run_brain_anomalydino.py <this folder>/src .

## Data and preprocessing

50 volumes drawn from the 504 IXI T2 volumes (sorted paths, shuffled with NumPy `default_rng(0)`, first 50; `../splits/anomalydino_ixi_t2_membank.csv`), skull-stripped. The central 80 % of axial slices are taken, every second one, giving 2,455 slices. Each slice is normalised to its 0.5 to 99.5 percentiles, repeated to three channels, and patches outside an Otsu brain mask are dropped.

## Command

    python run_brain_anomalydino.py --mode build_membank --model_name dinov2_vits14 --resolution 256 \
        --device cuda:0 --train_raw $IXI_T2 --n_ref_volumes 50 --slice_stride 2 \
        --central_fraction 0.8 --membank_path $OUT/membank.faiss --no_wandb

## Result

DINOv2 ViT-S/14, L2-normalised features of length 384, 147,808 patches, seed 0. Built in 35 seconds on one GPU (GPU type not recorded).
