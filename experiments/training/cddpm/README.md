# cDDPM

Upstream: https://github.com/FinnBehrendt/Conditioned-Diffusion-Models-UAD at commit `c5904a71ffd76900a0fd05da9d8a571fbeb2a146`.

## Setup

    git clone https://github.com/FinnBehrendt/Conditioned-Diffusion-Models-UAD cddpm && cd cddpm
    git checkout c5904a71ffd76900a0fd05da9d8a571fbeb2a146
    git apply <this folder>/changes.patch
    cp -r <this folder>/configs <this folder>/scripts .

`changes.patch`: PyTorch Lightning 2 compatibility and the data module `IXI_3T_15T_T2`.

## Data and preprocessing

IXI T2, HH and Guys, 504 volumes, skull-stripped (see `../README.md`). Split: 361 training, 92 validation, 51 healthy volumes held out (`../splits/cddpm_ixi_t2.csv`). Masks are the FSL FAST segmentation above zero. No registration to an atlas was applied, unlike the upstream preparation scripts.

`scripts/prepare_all_datasets.py` shows how volumes were linked and masks made (environment variables `BASE_DATASETS`, `OUTPUT_BASE`). It builds the two sites separately. The script that merged them into the training split was not kept; use the ids in the split file. Layout expected:

    $DATA_DIR/IXI_3T_15T_T2/Data/splits/IXI_3T_15T_T2_{train_fold0,val_fold0,test}.csv
    $DATA_DIR/IXI_3T_15T_T2/Data/Train/...

CSV columns: `img_name,img_path,mask_path,seg_path,age,label`; paths are relative to `$DATA_DIR/IXI_3T_15T_T2/Data`.

## Command

Set `DATA_DIR` and `LOG_DIR` in `pc_environment.env` (upstream `run.py` lets that file override the environment), then run the command below. `test_after_training` is on by default, but neither test set named in the data module config is in the list of the patched `src/train.py`, so both are skipped.

    python run.py experiment=cDDPM/cDDPM_IXI_3T_15T_T2

## Settings and checkpoint

ResNet-18 condition encoder trained together with the diffusion model (no pretraining), `imageDim: [192, 192, 100]`, `rescaleFactor: 2`, batch 32, learning rate 1e-4, 1600 epochs, 32-bit precision, seed 3141, one fold, prediction of x0, L1 loss, simplex noise, 500 test time steps.

Released file: `last_fold-1.ckpt` (the last epoch; the best validation epoch was 1426).

Hardware and time: 4 x V100 (DDP), about 2 hours.
