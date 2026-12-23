# Install

There are two ways to run MIRTO.

| | [Container](containers.md) | Python installation |
| --- | --- | --- |
| You need | Linux with Apptainer or Singularity | Linux, Python 3.11 or later, git |
| Weights | Inside `mirto-0.2.0.sif` | Downloaded with `mirto weights fetch` |
| FSL | Inside | You install it |
| Internet | Only to get the image | To install and to fetch the files |
| Best for | Using the methods, offline machines | Changing the code, using it from Python |

If you only want to run the methods, take the container.

## Python installation

[uv](https://docs.astral.sh/uv/) is a tool that installs Python packages.

```bash
git clone https://github.com/soumickmj/MIRTO.git
cd MIRTO
uv venv --python 3.12 && . .venv/bin/activate
uv pip install ".[models]"
```

`.[models]` installs PyTorch and the other packages that the methods and the preprocessing need. A plain `uv pip install .` is
enough for the evaluator.

Then get the weights and the code of each method's authors:

```bash
mirto weights fetch
mirto upstream fetch
mirto weights verify
mirto list
```

The authors' code is not part of this repository. `upstream fetch` downloads it from their pages at the version that was tested.

Both commands take `--method` for single methods, for example `mirto weights fetch --method reflect cddpm`, and `--folder` for
another place.

## FSL

FSL is a set of brain image programs from the University of Oxford. MIRTO uses `flirt` (registration) and `fast` (tissue maps).
You need it for scans that are not yet skull-stripped and registered, and for StRegA. Install it from
[fsl.fmrib.ox.ac.uk](https://fsl.fmrib.ox.ac.uk/) and set the variable `FSLDIR` to its folder. FSL is free for non-commercial use
only; read its licence.

## HD-BET

[HD-BET](https://github.com/MIC-DKFZ/HD-BET) finds the brain in a raw scan. It comes with `.[models]`. In a Python installation it
downloads its own weights from the internet the first time it is used.

## Where files are kept

| Variable | Meaning | Default |
| --- | --- | --- |
| `MIRTO_WEIGHTS` | Folder of the weights | `~/.cache/mirto/weights` |
| `MIRTO_UPSTREAM` | Folder of the authors' code | `~/.cache/mirto/upstream` |
| `MIRTO_HDBET` | Folder of the HD-BET weights | HD-BET's own folder, `~/hd-bet_params` |
| `FSLDIR` | Folder of FSL | none |

The containers set all of these.

## Tests

```bash
uv pip install ".[dev]"
pytest -m "not gpu and not weights"
ruff check .
```
