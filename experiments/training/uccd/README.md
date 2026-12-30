# UCCD (contrastive conditioned diffusion)

Upstream: https://github.com/CristianoPatricio/unsupervised-contrastive-cond-diff at commit `a14f764c7d63698ff3f1d0785f09ee1921ea366d`.

## Setup

In a Python 3.11 environment of its own ([how to make one](../../../docs/training.md#the-other-methods)):

    bash setup.sh uccd          # the script is one folder up

This makes the folder `uccd` with the authors' code at the commit above, `changes.patch` and our configuration files and modules, and installs the packages in `requirements.txt`.

`changes.patch`: PyTorch Lightning 2 compatibility, keeps the `_target_` of the data module from the config, lets environment variables take precedence over `pc_environment.env`, and adds `+weights=` for fine-tuning to `src/train.py`.

The upstream commit imports `src/models/modules/contrastive` and `src/models/modules/mi2` but does not contain them. The files here are ours. `losses.py` (the InfoNCE loss with epsilon) is our own implementation and was used in encoder training. `mi2` is an empty stub.

## Data and preprocessing

IXI T2, Guys and HH, 504 volumes, skull-stripped, with FSL FAST segmentations as masks (see `../README.md`). Split: 323 training, 80 validation, 101 healthy volumes held out (`../splits/uccd_ixi_t2.csv`). The data module reads `$DATA_DIR/Data/splits/T2_IXI_all_{train_fold0,val_fold0,test}.csv` with the columns `img_name,age,label,img_path,mask_path,seg_path`; paths are relative to `$DATA_DIR/Data`. `../make_splits.py` makes this layout, the masks and the tables from a folder of skull-stripped scans of your own. Volumes are resampled by the upstream code (`rescaleFactor: 2`, `imageDim: [192, 192, 100]`).

## Commands

Train the encoder and after it the diffusion model:

    python $MIRTO/experiments/training/make_splits.py uccd --healthy healthy --data data
    export DATA_DIR=$PWD/data LOG_DIR=$PWD WANDB_MODE=disabled
    cd uccd

    python run.py experiment=encoder_T2_IXI_all trainer.max_epochs=1200 \
        datamodule.cfg.num_workers=12 datamodule.cfg.batch_size=128

    python run.py experiment=cDDPM_T2_IXI_all \
        model.cfg.encoder_path=$LOG_DIR/logs/runs/Encoder_T2_IXI_all/<encoder run folder>

`encoder_path` must point to the encoder run folder that contains `checkpoints/`. The experiment file holds a placeholder, so set it on the command line. The batch must not be larger than the number of training scans: each scan gives one slice per step, and incomplete batches are dropped.

**Fine-tuning:** run the second command only, with `model.cfg.pretrained_encoder=False +weights=$PWD/../released/uccd/model.safetensors datamodule.cfg.lr=1e-5` in place of `model.cfg.encoder_path`. For LoRA of rank 8, add `+lora=8` as well.

## Settings and checkpoints

- Encoder: ResNet-50, mask ratio 0.65, loss on masked patches, temperature 0.07, epsilon 0.5, batch 128, up to 1200 epochs, one fold. The diffusion model loads the encoder checkpoint with the lowest validation loss (epoch 1080).
- Diffusion model: batch 32, learning rate 1e-4, 1200 epochs, 16-bit mixed precision, seed 3141, simplex noise, 500 test time steps, UNet width 128 with multipliers 1, 2, 2, conditioning size 128.
- Released file: `last_fold-1.ckpt` (the last epoch).

Hardware and time: diffusion stage on 1 x V100, about 4 hours.
