"""Train and fine-tune the methods with the code of their authors: prepare scans, train, convert the result, calibrate it.

One folder per network: model.safetensors, <method>.npz (calibration table) and thresholds.json, which ``mirto infer --weights``
reads, and ``training/`` with the prepared scans, the code, the checkpoints and the log. StRegA has its own code in train_strega.py.
"""
from __future__ import annotations

import contextlib
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np

from mirto.core import calibration
from mirto.core.io import InputError, find_scans, load_scan, scratch_in
from mirto.core.preprocess import brain_masks, oriented
from mirto.registry import every_method, weights_root

# length and its unit, batch, learning rate for training and for fine-tuning. Fine-tuning takes a tenth of the length
SETTINGS = {
    "reflect": (200, "epochs", 96, 1e-4, 1e-5),
    "uccd": (1200, "epochs", 32, 1e-4, 1e-5),
    "cddpm": (1600, "epochs", 32, 1e-4, 1e-5),
    "scrd4ad": (40_000, "iterations", 16, 1e-3, 1e-4),
    "madad": (200, "epochs", 48, 1.4e-4, 1e-5),
    "dinomaly2": (40_000, "iterations", 32, 2e-3, 2e-4),
    "itermask3d": (200, "epochs", 2, 1e-3, 1e-4),
    "strega": (100, "epochs", 64, 1e-4, 1e-5),
    "anomalydino": (0, "", 0, 0, 0),  # a memory bank, nothing is learnt
}


@dataclass
class Job:
    method: str
    work: Path  # the folder ``training`` of the output
    scans: int  # for training
    weights: str  # to start from, or empty
    lora: int  # rank, or 0
    length: int
    batch: int
    rate: float

    @property
    def start(self) -> list[str]:
        return (["--weights", self.weights] if self.weights else []) + (["--lora", str(self.lora)] if self.lora else [])

    @property
    def save_every(self) -> int:
        """Epochs between checkpoints: a stopped training loses at most a fifth."""
        return max(1, min(10, self.length // 5))

    def newest(self, pattern: str) -> Path | None:
        return max(self.work.glob(pattern), key=lambda p: p.stat().st_mtime, default=None)


def training_root() -> Path:
    root = os.environ.get("MIRTO_TRAINING")
    if not root or not Path(root).is_dir():
        raise InputError("the training code of this method is not in this installation. The container has it. For an installation in Python see docs/training.md")
    return Path(root)


# Each function yields the commands of one method: (arguments, folder that a stopped run leaves half-filled or None). They run in
# ``work/code``. A later command may depend on the files of an earlier one.


def _reflect(j: Job):
    common = ["--dtd-dir", "assets", "--global-batch-size", j.batch, "--no-wandb"]
    yield ["prepare_nifti_slices.py", "--raw-dir", "../healthy", "--cache-dir", "../slices"], j.work / "slices"
    yield ["train_REFLECT.py", "--dataset", "NIFTI", "--cache-dir", "../slices", "--modality", "T2", "--epochs", j.length, "--lr", j.rate,
           "--warmup-epochs", min(5, j.length // 10), "--ckpt-every", j.save_every, *common, *j.start], None  # fmt: skip
    first = j.newest("code/REFLECT_NIFTI*/*/checkpoints/last.pt")
    yield ["train_REFLECT-2.py", "--REFLECT-1-path", first, "--epochs", max(1, j.length // 4), "--lr", min(j.rate, 1e-5), *common,
           *(["--lora", j.lora] if j.lora else [])], None  # fmt: skip


def _uccd(j: Job):
    trained = j.scans - max(1, j.scans // 5)  # every scan gives one slice per step, and incomplete batches are dropped
    yield [training_root() / "make_splits.py", "uccd", "--healthy", "../healthy", "--data", "../data"], j.work / "data"
    if j.weights:
        start = ["model.cfg.pretrained_encoder=False", f"+weights={j.weights}"]
    else:
        yield ["run.py", "experiment=encoder_T2_IXI_all", f"trainer.max_epochs={j.length}", f"datamodule.cfg.batch_size={min(4 * j.batch, trained)}"], None
        start = [f"model.cfg.encoder_path={j.newest('logs/runs/Encoder_*/*')}"]
    yield ["run.py", "experiment=cDDPM_T2_IXI_all", *_hydra(j, trained), *start], None


def _cddpm(j: Job):
    yield [training_root() / "make_splits.py", "cddpm", "--healthy", "../healthy", "--data", "../data"], j.work / "data"
    yield ["run.py", "experiment=cDDPM/cDDPM_IXI_3T_15T_T2", "trainer.devices=1", "trainer.strategy=auto",
           *_hydra(j, j.scans - max(1, j.scans // 5)), *([f"+weights={j.weights}"] if j.weights else [])], None  # fmt: skip


def _hydra(j: Job, trained: int) -> list[str]:
    return [f"trainer.max_epochs={j.length}", f"datamodule.cfg.batch_size={min(j.batch, trained)}", f"datamodule.cfg.lr={j.rate}"] + ([f"+lora={j.lora}"] if j.lora else [])


def _anomalydino(j: Job):
    from mirto.inference.infer import pick_device

    yield ["run_brain_anomalydino.py", "--mode", "build_membank", "--device", pick_device("auto"), "--train_raw", "../healthy", "--membank_path", "../run/membank.faiss", "--no_wandb",
           *(["--extend", j.weights] if j.weights else [])], None  # fmt: skip


def _scrd4ad(j: Job):
    yield ["train_nifti.py", "--nifti-dirs", "../healthy", "--output", "../run", "--iterations", j.length, "--batch-size", j.batch, "--lr", j.rate, *j.start], j.work / "run"


def _madad(j: Job):
    last = j.newest("code/MAD-AD_*/*/checkpoints/last.pt")
    yield ["train-MAD-AD.py", "--model", "UNet_L", "--nifti-dir", "../healthy", "--modality", "T2", "--image-size", 256, "--epochs", j.length,
           "--global-batch-size", j.batch, "--lr", j.rate, "--warmup-epochs", min(7, j.length // 10), "--augmentation", "True",
           "--ckpt-every", j.save_every, *j.start, *(["--resume", last] if last else [])], None  # fmt: skip


def _dinomaly2(j: Job):
    yield ["dinomaly_brain.py", "--data_path", "../healthy", "--save_dir", "..", "--save_name", "run", "--total_iters", j.length, "--batch_size", j.batch,
           "--lr_scale", j.rate / 2e-3, "--ckpt_interval", max(1, min(1000, j.length // 5)), "--no_wandb", *j.start], None  # fmt: skip


def _itermask3d(j: Job):
    yield ["tools/preprocess_itermask.py", "--raw_dir", "../healthy", "--out_root", "../volumes", "--workers", 4], j.work / "volumes"
    yield ["train.py", "--save_name", "mine", "--train_modality", "image", "--train_data_path", "../volumes", "--train_batch_size", j.batch,
           "--epochs", j.length, "--save_epoch", max(1, j.length // 10), "--lr", j.rate, "--num_workers", 2, *j.start], None  # fmt: skip


# the commands, and where the trained network is
METHODS = {
    "reflect": (_reflect, "code/REFLECT-2_*/*/checkpoints/last.pt"),
    "uccd": (_uccd, "logs/runs/cDDPM_*/*/checkpoints/last_fold-1.ckpt"),
    "cddpm": (_cddpm, "logs/runs/*/*/checkpoints/last_fold-1.ckpt"),
    "anomalydino": (_anomalydino, "run/membank.safetensors"),
    "scrd4ad": (_scrd4ad, "run/final_model.pth"),
    "madad": (_madad, "code/MAD-AD_*/*/checkpoints/best_mse.pt"),
    "dinomaly2": (_dinomaly2, "run/model_final.pth"),
    "itermask3d": (_itermask3d, "run/mine_Epoch_*.pth"),
}


def train(method: str, data: Path, output: Path, tune: bool, weights: Path | None = None, lora: int = 0, epochs: int | None = None,
          iterations: int | None = None, batch: int | None = None, rate: float | None = None, preprocessed: bool = False, device: str = "auto") -> int:  # fmt: skip
    """Train ``method``, or with ``tune`` go on from ``weights`` (default: the released ones). A tenth of the scans is kept for the calibration."""
    from mirto.inference.infer import new_output, pick_device

    length, unit, usual_batch, *rates = SETTINGS[method]
    for name, given in (("epochs", epochs), ("iterations", iterations)):
        if given and name != unit:
            raise InputError(f"{every_method()[method]['name']} has no --{name}" + (f": its length is given with --{unit}" if unit else ""))
    if method == "anomalydino" and (lora or batch or rate):
        raise InputError("AnomalyDINO has no network to train, only a memory bank: leave --lora, --batch and --rate out")
    if tune:
        weights = (weights or weights_root() / method).resolve()
        if not (weights / "model.safetensors").exists():
            raise InputError(f"{weights} holds no model.safetensors")
    length = epochs or iterations or (max(1, length // 10) if tune else length)
    batch, rate = batch or usual_batch, rate or rates[tune]
    if method == "strega":
        from mirto import strega_cli

        return strega_cli.run_train(SimpleNamespace(data=data, output=output, weights=weights, lora=lora, epochs=length, batch=batch, rate=rate,
                                                    context=0.5, beta=0.01, seed=42, tune=tune, preprocessed=preprocessed, device=device))  # fmt: skip
    device = pick_device(device)
    if device == "cpu" and method != "anomalydino":
        raise InputError("training needs an NVIDIA GPU. In a container add --nv to the start line")
    if (output / "thresholds.json").exists():
        raise InputError(f"{output} holds a trained network already. Give another output folder")
    source, work = training_root() / method, output / "training"
    asked = dict(method=method, data=str(data.resolve()), weights=str(weights or ""), lora=lora, length=length, batch=batch, rate=rate, preprocessed=preprocessed)
    record = work / "settings.json"
    if record.exists():
        state = json.loads(record.read_text())
        if state["asked"] != asked:
            raise InputError(f"{output} holds an unfinished training with other settings. Give another output folder, or the same settings to go on")
        print("Going on with the unfinished training in this folder")
    else:
        unfinished = work / "PREPARING"
        if unfinished.exists():  # an earlier start was stopped while it prepared the scans
            shutil.rmtree(work)
        new_output(output)
        work.mkdir()
        unfinished.touch()
        state = dict(asked=asked, done=0, **share_out(data, work, preprocessed, device))
        shutil.copytree(source, work / "code", symlinks=True)
        subprocess.run(["chmod", "-R", "u+w", str(work / "code")], check=True)  # the files of the image are read only
        record.write_text(json.dumps(state, indent=1))
        unfinished.unlink()
    scratch_in(output)
    job = Job(method, work.resolve(), len(state["training"]), str(weights / "model.safetensors") if weights else "", lora, length, batch, rate)
    commands, result = METHODS[method]
    print(f"{every_method()[method]['name']}: {job.scans} scans for training, {len(state['calibration'])} for the calibration" + (f", {length} {unit}" if unit else ""), flush=True)
    for step, (command, half) in enumerate(commands(job), 1):
        if step <= state["done"]:
            continue
        if half:
            shutil.rmtree(half, ignore_errors=True)
        _run([str(c) for c in command], job.work)
        state["done"] = step
        record.write_text(json.dumps(state, indent=1))
    trained = job.newest(result)
    if trained is None:
        raise InputError(f"the training wrote no network. The messages are in {work / 'log.txt'}")
    module = import_module(every_method()[method]["module"])
    if method == "anomalydino":
        shutil.copy(trained, output / "model.safetensors")
    else:
        module.convert(trained, output)
    calibrate(method, output, [Path(p) for p in state["calibration"]], preprocessed, device)
    print(f"\nThe network is in {output}. Run it with:\n  mirto infer --method {method} --weights {output} --input t2.nii.gz --output results\n"
          f"{work} holds the prepared scans and the checkpoints. It is not needed for that, and can be deleted")  # fmt: skip
    return 0


def share_out(data: Path, work: Path, preprocessed: bool, device: str) -> dict[str, list[str]]:
    """Choose the scans for training and for calibration, and write the first as skull-stripped volumes to ``work/healthy``."""
    if not data.is_dir():
        raise InputError(f"{data} is not a folder. --data is a folder with scans of healthy people")
    scans = find_scans(data)
    if len(scans) < 4:
        raise InputError(f"{data} holds {len(scans)} scan(s): at least 4 are needed")
    random.Random(0).shuffle(scans)
    held = max(1, round(0.1 * len(scans)))
    training = strip(scans[held:], work / "healthy", preprocessed, device)
    if len(training) < 3:
        raise InputError("fewer than 3 scans can be used for training, see the lines above")
    return dict(training=training, calibration=[str(s.resolve()) for s in scans[:held]])


def strip(scans: list[Path], folder: Path, preprocessed: bool, device: str) -> list[str]:
    """Skull-stripped volumes in the array order (LPS) in which ``mirto infer`` shows them to the networks. Returns the scans used."""
    folder.mkdir(parents=True, exist_ok=True)
    print(f"Preparing {len(scans)} scan(s)" + ("" if preprocessed else ": brain extraction"), flush=True)
    used = []
    for i in range(0, len(scans), 16):  # hundreds of scans do not have to fit into the main memory
        good = []
        for path in scans[i : i + 16]:
            try:
                good.append((path, load_scan(path)))
            except InputError as e:
                print(f"  NOT USED, {e}")
        images = [image for _, image in good]
        masks = [1] * len(images) if preprocessed else brain_masks(images, device)
        for (path, image), mask in zip(good, masks):
            used.append(str(path))
            brain = nib.Nifti1Image(np.asarray(image.dataobj, np.float32) * mask, image.affine)
            nib.save(oriented(brain, "LPS"), folder / f"scan_{len(used):04d}.nii.gz")
        print(f"  {min(i + 16, len(scans))} of {len(scans)}", flush=True)
    return used


def _run(command: list[str], work: Path) -> None:
    """One script of the authors, as a single process. Its output goes to the screen and to ``log.txt``."""
    cache = training_root() / "cache"
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = dict(os.environ, RANK="0", LOCAL_RANK="0", WORLD_SIZE="1", MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), WANDB_MODE="disabled",
               HF_HOME=str(cache / "huggingface"), TORCH_HOME=str(cache / "torch"), DATA_DIR=str(work / "data"), LOG_DIR=str(work),
               ITM_OUTPUT_DIR=str(work / "run"), NUMBA_CACHE_DIR=str(work / "numba"), PYTHONUNBUFFERED="1")  # fmt: skip
    print(f"\n> {' '.join(command)}\n", flush=True)
    with (work / "log.txt").open("ab") as log:
        process = subprocess.Popen([sys.executable, "-W", "ignore", *command], cwd=work / "code", env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            for piece in iter(lambda: process.stdout.read1(65536), b""):
                log.write(piece)
                sys.stdout.write(piece.decode(errors="replace"))
                sys.stdout.flush()
        except BaseException:
            process.terminate()
            raise
        finally:
            code = process.wait()
    if code:
        raise InputError(f"the training stopped, see the lines above and {work / 'log.txt'}. The same command goes on from there. "
                         "If the GPU memory was full, start again in a new folder with a smaller --batch")  # fmt: skip


@contextlib.contextmanager
def own_weights(method: str, folder: Path, calibrated: bool = True):
    """The card of ``method`` with the weights and the calibration in ``folder`` in place of the released ones."""
    needed = ["model.safetensors"] + ([f"{method}.npz", "thresholds.json"] if calibrated else [])
    if missing := [name for name in needed if not (folder / name).exists()]:
        raise InputError(f"{folder} holds no {' and no '.join(missing)}" + ("" if "model.safetensors" in missing else f". Make them with: mirto calibrate --method {method} --weights {folder} --data ..."))
    before, shared = os.environ.get("MIRTO_WEIGHTS"), (weights_root() / "backbones").resolve()
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / method).symlink_to(folder.resolve())
        (Path(tmp) / "backbones").symlink_to(shared)  # the fixed networks of REFLECT, MAD-AD and AnomalyDINO
        os.environ["MIRTO_WEIGHTS"] = tmp
        try:
            yield dict(every_method()[method], calibration=str(folder.resolve()) if calibrated else None, own_weights=True)
        finally:
            os.environ.pop("MIRTO_WEIGHTS") if before is None else os.environ.update(MIRTO_WEIGHTS=before)


def calibrate(method: str, folder: Path, scans: list[Path], preprocessed: bool, device: str) -> None:
    """Table and thresholds of the network in ``folder``, from healthy scans that were not used to train it. Written next to the weights."""
    from mirto.inference.infer import make_tissue_maps, prepare_cases, run_method

    print(f"\nCalibration with {len(scans)} scan(s)", flush=True)
    scratch_in(folder)
    counts, maps = [], []
    with own_weights(method, folder, calibrated=False) as card, tempfile.TemporaryDirectory() as tmp:
        cases = prepare_cases(scans, Path(tmp), device, preprocessed, False, False)
        if "tissue" in card["needs"]:
            make_tissue_maps(cases, Path(tmp))
        outcome = run_method(card, cases, Path(tmp), device)
        for name in cases:
            if outcome[name] != "ok":
                counts.append(f"{name}: {outcome[name]}")
                continue
            with np.load(Path(tmp) / name / method / "z.npz") as f:
                maps.append((np.nan_to_num(f["z"]), np.isfinite(f["z"])))
    if not maps:
        raise InputError("\n".join([f"no scan could be used for the calibration. The weights are in {folder}. Calibrate them with: mirto calibrate", *counts]))
    print("\n".join([*counts, f"Threshold per mean false-positive volume (cm3): {calibration.fit(method, maps, folder)}"]))
    if len(maps) < 20:
        print("20 or more healthy scans are recommended for the thresholds. To add some: mirto calibrate")


def convert(method: str, checkpoint: Path, folder: Path) -> None:
    """A checkpoint of the training code to ``folder/model.safetensors``."""
    if not checkpoint.is_file():
        raise InputError(f"{checkpoint} does not exist")
    folder.mkdir(parents=True, exist_ok=True)
    if method == "anomalydino":
        shutil.copy(checkpoint, folder / "model.safetensors")
    else:
        import_module(every_method()[method]["module"]).convert(checkpoint, folder)
