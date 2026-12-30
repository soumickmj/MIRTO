# Container

A container image is one file with the program, Python, the libraries and FSL inside. You need only Apptainer or Singularity, and
an NVIDIA driver if you want to use a GPU. The image uses CUDA 12.6. There is no Docker image.

| Image | Holds | Weights | Size | Download page |
| --- | --- | --- | --- | --- |
| `mirto-0.3.0.sif` | All nine methods, to run, train and fine-tune | Inside. Needs no network | 11.6 GB | [MIRTO-containers](https://huggingface.co/soumickmj/MIRTO-containers) |

The commands below say `apptainer`. `singularity` takes the same commands. On a cluster you may have to load it first, for example
with `module load singularity`.

## Download

In a terminal, go to the folder where the image should be kept, then type:

```bash
apptainer pull https://huggingface.co/soumickmj/MIRTO-containers/resolve/main/mirto-0.3.0.sif
```

You can also download the file with a web browser from the download page.

## Check the download

A *SHA-256* is a fingerprint of a file. If your file has the same fingerprint as the published one, it arrived complete and
unchanged.

```bash
sha256sum mirto-0.3.0.sif
```

For `mirto-0.3.0.sif` the result must be:

```text
ed9858b0e52506e05dc52523990c4e4f5727fd53b7304d276cf2c5363600799f
```

The download page also has the file `mirto-0.3.0.sif.sha256`. Put it beside the image and `sha256sum -c mirto-0.3.0.sif.sha256`
does the comparison for you: it prints `OK`.

If it differs, delete the file and download it again.

## Start it

```bash
apptainer run mirto-0.3.0.sif              # in a terminal: the menu
apptainer run mirto-0.3.0.sif list         # everything after the image is a mirto command
apptainer run-help mirto-0.3.0.sif         # a short help text
```

## Folders: what the container can see

A container is closed off from parts of your computer. A *bind* opens a folder to it, and gives that folder a name inside.

```text
--bind /home/maria/scans:/data:ro
        ^ folder on your computer
                          ^ its name inside the container
                                ^ read only: the program cannot change anything there
```

With this bind, the file `/home/maria/scans/t2.nii.gz` is `/data/t2.nii.gz` inside. In a command, always write the inside name.

The full line:

```bash
apptainer run --nv --bind /path/to/my/scans:/data:ro --bind $PWD:/work --pwd /work mirto-0.3.0.sif
```

| Part | Meaning |
| --- | --- |
| `--nv` | Use the NVIDIA GPU of the computer |
| `--bind /path/to/my/scans:/data:ro` | Your scans, read only |
| `--bind $PWD:/work` | Your current folder (`$PWD`), for the results |
| `--pwd /work` | Start in that folder |

A path with spaces needs quotes: `--bind "/path/with spaces:/data:ro"`.

By default Apptainer also shows your home folder to the container. A site can change these defaults.

## With or without a GPU

With `--nv` and an NVIDIA GPU, the methods run on the GPU. Without it they run on the processor (CPU), which is much slower.
`--device cpu` forces the CPU.

Time for one prepared scan on 10 CPU cores: StRegA a few seconds (after FSL FAST), SCRD4AD, cDDPM and AnomalyDINO under a minute,
Dinomaly2 one minute, UCCD two minutes. Estimated from a few slices: IterMask3D 10 minutes, MAD-AD and REFLECT about half an hour.
`mirto list` shows the times on a GPU (Tesla V100). FSL FAST takes some minutes per scan in every case.

## Train and fine-tune

`mirto train` and `mirto finetune` work in the image for all nine methods, without a network connection:
[train and fine-tune](training.md#in-the-container). The training code is in `/opt/mirto/training`. It is copied to the output folder when a
training starts, so you can read there what was run.

## Computers without internet

`mirto-0.3.0.sif` needs no network.

1. Download the image on a computer with internet.
2. [Check it](#check-the-download).
3. Copy the file to the other computer, with the method your site allows.
4. Check it again there.
5. Run `apptainer run --nv mirto-0.3.0.sif check`.

The file system of a USB drive may refuse very large files. FAT32 does, above 4 GB.

## Build the image yourself

You need Apptainer or Singularity, [uv](https://docs.astral.sh/uv/), internet, and a copy of the repository. The build also needs
these folders in it:

- `weights/hdbet/`: the HD-BET weights (`dataset.json`, `plans.json`, `fold_all/checkpoint_final.pth`). HD-BET puts them in
  `~/hd-bet_params/release_2.0.0/` when it first runs; copy that folder's content.
- The Python packages are pinned, with their hashes, in `containers/requirements.lock`.
- `weights/mirto/`: `mirto weights fetch --folder weights/mirto`.

The build fetches the training code of the authors and the fixed networks at pinned versions. The packages for training are pinned in
`containers/training.lock`.

```bash
containers/build.sh mirto       # writes dist/mirto-0.3.0.sif
```

The script first builds a base image with the shared software. Without root rights, and where user namespaces are on, write
`SIF_BUILD_FLAGS=--fakeroot containers/build.sh mirto`. Put `APPTAINER_TMPDIR` (or `SINGULARITY_TMPDIR`) on a disk with 60 GB free.
`BASE_IMAGE=<registry image>` replaces the default `python:3.12-slim`.

## Licences in the image

FSL may be used for non-commercial purposes only. Its source code is in `/opt/fsl/src` and its licence in `/opt/fsl/LICENCE.FSL`.
`apptainer run mirto-0.3.0.sif licences` lists the licence of every method. See [licensing](licensing.md).
