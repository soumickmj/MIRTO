# SCRD4AD

Upstream: https://github.com/MedAITech/SCRD4AD at commit `cc64fa946ee22b4f43639b8b5a6597fce0d7f00b`.

## Setup

In a Python 3.11 environment of its own:

    bash setup.sh scrd4ad          # the script is one folder up

This makes the folder `scrd4ad` with the authors' code at the commit above, `changes.patch` and our script, and installs the packages in `requirements.txt`. The ImageNet weights of the encoder are downloaded when training starts.

`changes.patch` only makes the import of the upstream image dataset optional in `utils.py`. `train_nifti.py` holds the data loader and the training loop; network, loss and noise come from the authors' code.

## Data and preprocessing

A folder of skull-stripped `.nii.gz` scans. Axial slices from 10 % to 90 % of the volume, each scaled to its minimum and maximum, resized to 256, repeated to three channels and normalised with the ImageNet statistics. All slices are held in memory (about 27 MB per scan with 130 slices).

The released weights: IXI T2, HH (3 T), 185 volumes (`../splits/ixi_t2_hh_3t.csv`), 19,101 slices.

## Command

    cd scrd4ad
    python train_nifti.py --nifti-dirs ../healthy --output ../run

The result is `../run/final_model.pth`.

**Fine-tuning:** add `--weights released/scrd4ad/model.safetensors --lr 1e-4` and a smaller number of `--iterations`.

## Settings and checkpoint

40,000 iterations (34 epochs), batch 16, Adam with learning rate 1e-3 and betas (0.5, 0.999), noise weight 0.2, seed 111, 4 workers (script defaults). Checkpoints every 10,000 iterations; the final model (`final_model.pth`) is used, with no selection. 161.1 million parameters.

`train_nifti.py` was rewritten for this repository, with the same slices and settings as the version used for the released weights. One default differs: the array axes are turned to `LPS`, the order that `mirto` shows the network. The released weights were trained in `LAS` order (`--orientation LAS`).

Hardware and time of the released weights: not recorded.
