import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from mirto import training
from mirto.core.io import InputError

SCRIPT = """
import argparse, pathlib, torch
p = argparse.ArgumentParser()
for name in ("--nifti-dirs", "--output", "--iterations", "--batch-size", "--lr", "--weights", "--lora"):
    p.add_argument(name)
a = p.parse_args()
if pathlib.Path("stop").exists():
    raise SystemExit("stopped on purpose")
out = pathlib.Path(a.output); out.mkdir()
scans = len(list(pathlib.Path(a.nifti_dirs).glob("*.nii.gz")))
torch.save({"scans": torch.tensor(scans), "length": torch.tensor(int(a.iterations)), "lora": torch.tensor(int(a.lora or 0))}, out / "final_model.pth")
"""


@pytest.fixture
def place(tmp_path, monkeypatch):
    """Ten scans in another axis order, a stand-in for the training code, and no GPU, brain extraction or calibration."""
    data = tmp_path / "data"
    data.mkdir()
    volume = np.zeros((100, 90, 80), np.float32)
    volume[20:60, 20:70, 20:70] = 1
    volume[50:60, 20:70, 20:70] = 5  # bright towards the right
    for i in range(10):
        nib.save(nib.Nifti1Image(volume, np.diag([1.5, 1.5, 1.5, 1])), data / f"person_{i}.nii.gz")  # RAS
    code = tmp_path / "code"
    (code / "scrd4ad").mkdir(parents=True)
    (code / "scrd4ad" / "train_nifti.py").write_text(SCRIPT)
    monkeypatch.setenv("MIRTO_TRAINING", str(code))
    monkeypatch.setattr("mirto.inference.infer.pick_device", lambda _: "cuda")
    monkeypatch.setattr(training, "brain_masks", lambda images, _: [np.ones(i.shape) for i in images])
    calls = []

    def calibrate(*a):
        calls.append(a)
        (a[1] / "thresholds.json").touch()

    monkeypatch.setattr(training, "calibrate", calibrate)
    return data, tmp_path / "out", calls


def test_train(place):
    data, out, calls = place
    training.train("scrd4ad", data, out, False, iterations=7)
    state = load_file(out / "model.safetensors")
    assert (int(state["scans"]), int(state["length"]), int(state["lora"])) == (9, 7, 0)
    kept, used = calls[0][2], json.loads((out / "training/settings.json").read_text())["training"]
    assert len(kept) == 1 and not {str(k) for k in kept} & set(used)
    scan = nib.load(out / "training/healthy/scan_0001.nii.gz")
    assert nib.aff2axcodes(scan.affine) == ("L", "P", "S")
    assert np.asarray(scan.dataobj)[45, 40, 40] == 5  # still on the right side
    with pytest.raises(InputError, match="already"):
        training.train("scrd4ad", data, out, False, iterations=7)


def test_finetune_goes_on_after_a_stop(place, tmp_path):
    data, out, _ = place
    start = tmp_path / "start"
    start.mkdir()
    (start / "model.safetensors").touch()
    stop = tmp_path / "code/scrd4ad/stop"
    stop.touch()
    with pytest.raises(InputError, match="stopped"):
        training.train("scrd4ad", data, out, True, start, lora=4)
    with pytest.raises(InputError, match="other settings"):
        training.train("scrd4ad", data, out, True, start, lora=8)
    (out / "training/code/stop").unlink()
    training.train("scrd4ad", data, out, True, start, lora=4)
    state = load_file(out / "model.safetensors")
    assert (int(state["length"]), int(state["lora"])) == (4000, 4)


def test_a_stopped_calibration_is_done_again(place, monkeypatch):
    data, out, calls = place
    with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        m.setattr(training, "calibrate", lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
        training.train("scrd4ad", data, out, False, iterations=7)
    training.train("scrd4ad", data, out, False, iterations=7)
    assert len(calls) == 1 and (out / "thresholds.json").exists()


def test_wrong_requests(place):
    data, out, _ = place
    with pytest.raises(InputError, match="--iterations"):
        training.train("scrd4ad", data, out, False, epochs=3)
    with pytest.raises(InputError, match="memory bank"):
        training.train("anomalydino", data, out, True, lora=8)
    (out / "training").mkdir(parents=True)
    (out / "training/mine.txt").touch()
    with pytest.raises(InputError, match="not empty"):
        training.train("scrd4ad", data, out, False)
    assert (out / "training/mine.txt").exists()


@pytest.mark.parametrize("method", training.METHODS)
def test_every_command_is_complete(method, tmp_path, monkeypatch):
    monkeypatch.setenv("MIRTO_TRAINING", str(tmp_path))
    for weights, lora in (("", 0), ("/w/model.safetensors", 0), ("/w/model.safetensors", 8)):
        length, _, batch, rate, _ = training.SETTINGS[method]
        job = training.Job(method, Path(tmp_path), 6, weights, lora, length, batch, rate)
        steps = [" ".join(map(str, c)) for c, _ in training.METHODS[method][0](job)]
        assert any(weights in s for s in steps)
        assert any("lora" in s for s in steps) == (lora > 0 and method != "anomalydino")


def test_own_weights(tmp_path, monkeypatch):
    monkeypatch.setenv("MIRTO_WEIGHTS", str(tmp_path / "released"))
    (tmp_path / "mine").mkdir()
    torch.save({}, tmp_path / "mine/model.safetensors")
    with pytest.raises(InputError, match="mirto calibrate"), training.own_weights("madad", tmp_path / "mine"):
        pass
    with training.own_weights("madad", tmp_path / "mine", calibrated=False) as card:
        assert (training.weights_root() / "madad/model.safetensors").exists() and card["calibration"] is None
    assert training.weights_root() == tmp_path / "released"
