# Requirements

## To run the methods

| | [Container](containers.md) | [Python](install.md) |
| --- | --- | --- |
| System | Linux | Linux |
| Install yourself | Apptainer or Singularity | A package manager ([uv](install.md#2-install-the-packages) recommended; pip, conda or Poetry), Python 3.11 or later, git, FSL |
| Comes along | All methods, their weights, everything to train and fine-tune them, FSL, HD-BET, PyTorch | PyTorch, HD-BET; weights and code are fetched with two commands |
| GPU | NVIDIA, with a driver for CUDA 12.6 | NVIDIA, with a driver that fits your PyTorch |
| Disk | 12 GB for the image | 20 GB for packages, weights and code |
| Internet | To download the image | To install and to fetch the files |

Without a GPU, add `--device cpu`: every method also runs on the CPU, but slowly. The GPU memory each method needs is in the
[overview of the methods](methods.md#overview).

FSL is needed for scans that are not yet skull-stripped and registered, and for StRegA. It is for non-commercial use.

## Scans

T2-weighted brain scans, as NIfTI or DICOM. [Input data](input-data.md) lists the details.

## To train or fine-tune

- The [container](training.md#in-the-container), for all nine methods. Nothing else has to be installed
- Without the container: the Python installation for StRegA; for the other methods git and a Python 3.11 environment for each.
  [One command](training.md#2-set-the-method-up) fetches the code of the authors and installs the packages
- An NVIDIA GPU. The [training notes](https://github.com/soumickmj/MIRTO/tree/HEAD/experiments/training) name the GPUs used for the
  released weights
- T2 scans of healthy people. `mirto train` and `mirto finetune` set a tenth of them aside for the calibration

## To test

Scans with a reference segmentation, see [test](testing.md). The evaluator alone needs no GPU and no PyTorch: `uv pip install .` is enough.
