# AnomalyDINO

Upstream: https://github.com/dammsi/AnomalyDINO at commit `b9d1c2648e3a5247437d4d953d907a8f3d994457` (Apache-2.0).

There is no training: a memory bank of DINOv2 features is built from healthy slices. Upstream files are unchanged, so there is no patch.

## Setup

In a Python 3.11 environment of its own ([how to make one](../../../docs/training.md#the-other-methods)):

    bash setup.sh anomalydino          # the script is one folder up

This makes the folder `anomalydino` with the authors' code and our scripts at the commit above, and installs the packages in `requirements.txt`.

## Data and preprocessing

50 volumes drawn from the 504 IXI T2 volumes (sorted paths, shuffled with NumPy `default_rng(0)`, first 50; `../splits/anomalydino_ixi_t2_membank.csv`), skull-stripped. The central 80 % of axial slices are taken, every second one, giving 2,455 slices. Each slice is normalised to its 0.5 to 99.5 percentiles, repeated to three channels, and patches outside an Otsu brain mask are dropped.

## Command

    cd anomalydino
    python run_brain_anomalydino.py --mode build_membank --model_name dinov2_vits14 --resolution 256 \
        --device cuda:0 --train_raw ../healthy --n_ref_volumes 50 --slice_stride 2 \
        --central_fraction 0.8 --membank_path ../membank.faiss --no_wandb

The bank is written twice: `membank.faiss` for the authors' code, and `membank.safetensors`, the file that `mirto` reads. With fewer than 50 scans, all of them are used.

## Result

DINOv2 ViT-S/14, L2-normalised features of length 384, 147,808 patches, seed 0. Built in 35 seconds on one GPU.

**Adding scans to the released memory bank:** add `--extend ../released/anomalydino/model.safetensors`.
