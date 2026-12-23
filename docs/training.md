# Train and fine-tune

The released weights are ready to use; training is needed only for weights of your own. All methods learn from scans of healthy people.

The training code belongs to the authors of each method. MIRTO adds the changes, scripts and settings that were used for the released
weights, one folder per method in [experiments/training](https://github.com/soumickmj/MIRTO/tree/HEAD/experiments/training). StRegA has a command of its own.

## 1. Prepare the scans

Training scans are skull-stripped:

```bash
hd-bet -i raw -o healthy
```

UCCD, cDDPM and StRegA also need the tissue map of FSL FAST. Intensity scaling and slice selection are done by the scripts of each method.
The [splits](https://github.com/soumickmj/MIRTO/tree/HEAD/experiments/training/splits) list the IXI subjects behind the released weights.

## 2. Train

### StRegA

```bash
mirto upstream fetch --method strega
strega train --data healthy_raw --output network
```

`strega train` prepares raw scans, trains and calibrates; `strega infer --weights network` runs the result. The
[StRegA manual](https://github.com/soumickmj/StRegA/blob/HEAD/docs/train.md) describes it in full.

### The other methods

REFLECT and SCRD4AD are set up by one command, in a Python 3.11 environment of their own. SCRD4AD, from setup to result, with the
skull-stripped scans in `healthy`:

```bash
bash $MIRTO/experiments/training/setup.sh scrd4ad     # $MIRTO: your clone of the MIRTO repository
cd scrd4ad
python train_nifti.py --nifti-dirs ../healthy --output ../run
```

REFLECT:

```bash
bash $MIRTO/experiments/training/setup.sh reflect
cd reflect
python prepare_nifti_slices.py --raw-dir ../healthy --cache-dir ../slices
torchrun --standalone --nproc_per_node=1 train_REFLECT.py --dataset NIFTI --cache-dir ../slices \
    --dtd-dir assets --modality T2 --no-wandb
torchrun --standalone --nproc_per_node=1 train_REFLECT-2.py --dtd-dir assets --no-wandb \
    --REFLECT-1-path ./REFLECT_NIFTI_UNet_L_T2_256_kl_f8/000-UNet_L-T2/checkpoints/last.pt
```

The other methods follow the same steps by hand, shown here for MAD-AD:

```bash
git clone https://github.com/farzad-bz/MAD-AD && cd MAD-AD
git checkout <commit named in the README>                  # the version the changes belong to
git apply $MIRTO/experiments/training/madad/changes.patch
cp $MIRTO/experiments/training/madad/*.py .
```

Then start the command in the README of the method:

| Method | What is trained | Command and settings |
| --- | --- | --- |
| REFLECT | A flow in two stages, on a fixed autoencoder | [reflect](https://github.com/soumickmj/MIRTO/tree/HEAD/experiments/training/reflect) |
| UCCD | First the encoder, then the diffusion model | [uccd](https://github.com/soumickmj/MIRTO/tree/HEAD/experiments/training/uccd) |
| cDDPM | Encoder and diffusion model together | [cddpm](https://github.com/soumickmj/MIRTO/tree/HEAD/experiments/training/cddpm) |
| AnomalyDINO | Nothing; a memory bank is built from healthy scans | [anomalydino](https://github.com/soumickmj/MIRTO/tree/HEAD/experiments/training/anomalydino) |
| SCRD4AD | The decoder of a teacher and student pair | [scrd4ad](https://github.com/soumickmj/MIRTO/tree/HEAD/experiments/training/scrd4ad) |
| MAD-AD | A masked diffusion model, on a fixed autoencoder | [madad](https://github.com/soumickmj/MIRTO/tree/HEAD/experiments/training/madad) |
| Dinomaly2 | A decoder on fixed DINOv2 features | [dinomaly2](https://github.com/soumickmj/MIRTO/tree/HEAD/experiments/training/dinomaly2) |
| IterMask3D | A 3-D network | [itermask3d](https://github.com/soumickmj/MIRTO/tree/HEAD/experiments/training/itermask3d) |

## 3. Fine-tune

Fine-tuning starts from the released weights in place of random ones. Fetch them, load them where the training script has built its
network, lower the learning rate, and train as above on your own healthy scans.

```bash
mirto weights fetch --method madad --folder released
```

| Method | How to start from the released weights |
| --- | --- |
| AnomalyDINO | Build a new memory bank from your scans. Nothing else is needed |
| MAD-AD | Write a start file (below) and add `--resume start.pt` |
| IterMask3D | Add the line below after `model = UNET3D(...)` in `train.py` |
| REFLECT | Add `--weights released/reflect/model.safetensors --lr 1e-5` to the first `torchrun` command, then run the second as usual |
| SCRD4AD | Add `--weights released/scrd4ad/model.safetensors --lr 1e-4` to the command |
| Dinomaly2 | The same line with `core` in place of `model`, after `core = ...` in `dinomaly_brain.py` |
| UCCD, cDDPM | Add the lines below before `trainer.fit` in `src/train.py`. For UCCD, also add `model.cfg.pretrained_encoder=False` to the command: the released file holds the encoder |
| StRegA | See [fine-tune](https://github.com/soumickmj/StRegA/blob/HEAD/docs/fine-tune.md) in the StRegA manual |

Start file for MAD-AD:

```python
import torch
from safetensors.torch import load_file

torch.save({"model": load_file("released/madad/model.safetensors")}, "start.pt")
```

IterMask3D and Dinomaly2, with the name of the method in the path:

```python
from safetensors.torch import load_file

model.load_state_dict(load_file("released/itermask3d/model.safetensors"))
```

UCCD and cDDPM, whose released files hold two networks:

```python
from safetensors.torch import load_file

released = load_file("released/cddpm/model.safetensors")
encoder = {k.removeprefix("encoder."): v for k, v in released.items() if k.startswith("encoder.")}
unet = {k.removeprefix("unet."): v for k, v in released.items() if k.startswith("unet.")}
model.encoder.load_state_dict(encoder)              # UCCD: model.encoder.encoder
model.diffusion.model.load_state_dict(unet)
```

## 4. Calibrate and run

Copy the released folder of the method, then replace the weights in it by yours. The copy also brings the fixed networks that REFLECT, MAD-AD
and AnomalyDINO use.

```bash
mirto weights fetch --method madad --folder my_weights
mirto upstream fetch --method madad
```

```python
from pathlib import Path
from mirto.methods import madad      # the module has the name of the method

madad.convert(Path("checkpoints/best_mse.pt"), Path("my_weights/madad"))
```

The thresholds that come with MIRTO belong to the released weights. New weights need a calibration of their own, from healthy scans that
were not used for training.
[own_weights.py](https://github.com/soumickmj/MIRTO/tree/HEAD/experiments/training/own_weights.py) makes it and then runs the method with it:

```bash
export MIRTO_WEIGHTS=my_weights
python own_weights.py calibrate --method madad --input-folder healthy_raw --output calibration
python own_weights.py infer --method madad --input-folder scans --output results
```

The [results](results.md) have the same form as with `mirto infer`, and can be [tested](testing.md) in the same way.
