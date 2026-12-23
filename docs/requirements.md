# Requirements

## To run the methods

| | [Container](containers.md) | [Python](install.md) |
| --- | --- | --- |
| System | Linux | Linux |
| Install yourself | Apptainer or Singularity | A package manager ([uv](install.md#2-install-the-packages) recommended; pip, conda or Poetry), Python 3.11 or later, git, FSL |
| Comes along | All methods, their weights, FSL, HD-BET, PyTorch | PyTorch, HD-BET; weights and code are fetched with two commands |
| GPU | NVIDIA, with a driver for CUDA 12.6 | NVIDIA, with a driver that fits your PyTorch |
| Disk | 11 GB for the image | 20 GB for packages, weights and code |
| Internet | To download the image | To install and to fetch the files |

Without a GPU, add `--device cpu`: every method also runs on the CPU, but slowly. The GPU memory each method needs is in the
[overview of the methods](methods.md#overview).

FSL is needed for scans that are not yet skull-stripped and registered, and for StRegA. It is for non-commercial use.

## Scans

T2-weighted brain scans, as NIfTI or DICOM. [Input data](input-data.md) lists the details.

## To train or fine-tune

- StRegA: the container or the Python installation, nothing else
- The other eight methods: git, and a Python 3.11 environment for each method. [One command](training.md#the-other-methods) fetches the
  code of the authors and installs the packages
- An NVIDIA GPU. The [training notes](https://github.com/soumickmj/MIRTO/tree/HEAD/experiments/training) name the GPUs used for the
  released weights
- Scans of healthy people for training, and others for the [calibration](training.md#4-calibrate-and-run)

## To test

Scans with a reference segmentation, see [test](testing.md). The evaluator alone needs no GPU and no PyTorch: `uv pip install .` is enough.
