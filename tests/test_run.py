"""The whole run with a stand-in method: commands, worker process, files, privacy."""
import csv
import json
import os

import nibabel as nib
import numpy as np
import pytest
import yaml

from mirto import cli, registry
from mirto.inference.infer import decide

FAKE = '''
import numpy as np
from mirto.methods.base import Bank, Method
class Adapter(Method):
    def load(self): pass
    def run(self, t2, extra):
        if (self.weights / "break").exists(): raise ValueError("broken on purpose")
        m = np.pad(t2 / t2.max(), ((8, 8), (8, 8), (0, 0))).transpose(2, 0, 1).astype(np.float32)
        return Bank(m, np.arange(len(m)))
'''


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """``strega`` geometry with a method that returns the scan itself as its map."""
    (tmp_path / "fake_adapter.py").write_text(FAKE)
    (tmp_path / "weights" / "strega").mkdir(parents=True)
    (tmp_path / "weights" / "strega" / "model.safetensors").write_bytes(b"x")
    (tmp_path / "upstream" / "strega").mkdir(parents=True)
    monkeypatch.setenv("MIRTO_WEIGHTS", str(tmp_path / "weights"))
    monkeypatch.setenv("MIRTO_UPSTREAM", str(tmp_path / "upstream"))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(tmp_path), os.environ.get("PYTHONPATH", "")]))
    card = dict(registry.every_method()["strega"], module="fake_adapter", needs=["t2"], own_weights=True)
    monkeypatch.setitem(registry.every_method(), "strega", card)
    return tmp_path


def run(*args) -> int:
    with pytest.raises(SystemExit) as e:
        cli.main([str(a) for a in args])
    return e.value.code


def test_results_are_complete_and_hold_no_name(fake, atlas_scan):
    out = fake / "out"
    assert run("infer", "--method", "strega", "--input", atlas_scan, "--preprocessed", "--output", out, "--device", "cpu") == 0
    case = out / "case_001"
    result = json.loads((case / "strega" / "result.json").read_text())
    mask, scan = nib.load(case / "strega" / "mask_native.nii.gz"), nib.load(atlas_scan)
    assert mask.shape == scan.shape and np.allclose(mask.affine, scan.affine)
    assert result["volume_above_threshold_cm3"] == pytest.approx(np.asarray(mask.dataobj).sum() / 1000, abs=0.01)
    with (case / "strega" / "slices.csv").open() as f:
        slices = list(csv.DictReader(f))
    assert sum(s["anomaly"] == "true" for s in slices) == result["slices_anomalous"] <= len(slices)
    with (out / "summary.csv").open() as f:
        assert next(csv.DictReader(f))["anomaly"] == str(result["anomaly"]).lower()
    for file in out.rglob("*"):
        assert "Jane" not in file.name
        if file.is_file() and file.name != "case_key.csv":
            assert b"Jane_Doe" not in file.read_bytes()
    assert "Jane_Doe" in (out / "case_key.csv").read_text()
    assert "Research use only" in (case / "report.html").read_text(encoding="utf-8")
    assert run("infer", "--method", "strega", "--input", atlas_scan, "--preprocessed", "--output", out, "--device", "cpu") == 2  # not empty


def test_answer_per_slice_and_per_volume():
    brain = np.zeros((40, 40, 5), bool)
    brain[:, :, :4] = True
    z = np.where(brain, 0.0, np.nan)
    z[:, :, 3] = np.nan  # the method did not look here
    z[:20, :10, 1] = 3.0  # 200 of 4800 analysed mm3
    slices, volume = decide(z, brain, 2.0, limit=0.15)  # the share of every slice is 50 mm2
    assert [s["slice"] for s in slices] == [0, 1, 2, 3] and [s["anomaly"] for s in slices] == [False, True, False, "not analysed"]
    assert volume == pytest.approx(0.2) and slices[1]["area_above_threshold_cm2"] == 2.0 and slices[1]["area_limit_cm2"] == 0.5
    assert not any(s["anomaly"] is True for s in decide(z, brain, 2.0, limit=0.6)[0])  # exactly the share is not above it


def test_one_bad_scan_does_not_stop_the_others(fake, atlas_scan, tmp_path):
    folder = tmp_path / "scans"
    folder.mkdir()
    (folder / "a.nii.gz").write_bytes(b"broken")
    (folder / "b.nii.gz").symlink_to(atlas_scan)
    assert run("infer", "--method", "strega", "--input-folder", folder, "--preprocessed", "--output", tmp_path / "o", "--device", "cpu") == 1
    assert (tmp_path / "o" / "case_001" / "NOT_ANALYSED.txt").exists()
    assert (tmp_path / "o" / "case_002" / "strega" / "mask_native.nii.gz").exists()


def test_a_method_that_fails_is_reported(fake, atlas_scan):
    (fake / "weights" / "strega" / "break").touch()
    assert run("infer", "--method", "strega", "--input", atlas_scan, "--preprocessed", "--output", fake / "o", "--device", "cpu") == 1
    assert "broken on purpose" in (fake / "o" / "case_001" / "strega" / "FAILED.txt").read_text()
    assert "did not finish" in (fake / "o" / "case_001" / "report.html").read_text(encoding="utf-8")


@pytest.mark.parametrize("args", [["infer", "--method", "nothing", "--input", "x", "--output", "y"], ["info", "nothing"]])
def test_wrong_requests_end_with_one_sentence(args, capsys):
    assert run(*args) == 2
    assert "unknown method" in capsys.readouterr().err


def test_registry_is_complete():
    with open(registry.__file__.replace("__init__.py", "methods.yaml")) as f:
        cards = yaml.safe_load(f)
    sources = json.loads((registry.DATA / "upstream.json").read_text())
    tables = json.loads((registry.DATA / "calibration" / "thresholds.json").read_text())
    assert len(cards) == 9
    for card in cards:
        assert card["id"] in sources and len(sources[card["id"]]["commit"]) == 40
        assert set(tables[card["id"]]) == {"5", "10", "20", "40"} and (registry.DATA / "calibration" / f"{card['id']}.npz").exists()
        assert all(card.get(k) for k in ("name", "short", "what", "training", "coverage", "random", "licence", "citation", "url"))


def test_menu_builds_the_command(fake, atlas_scan, monkeypatch, capsys):
    number = str(list(registry.methods()).index("strega") + 1)
    answers = iter(["1", str(atlas_scan), "y", f"?{number}", "nonsense", "StRegA", "7", "5", str(fake / "out"), "n", "q"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    from mirto.menu import menu

    assert menu() == 0
    said = capsys.readouterr().out
    assert f"mirto infer --method strega --input {atlas_scan} --budget 5 --output {fake / 'out'} --preprocessed" in said
    assert "trained on:" in said and said.count("Not understood") == 1


def test_method_list_in_two_steps(monkeypatch, capsys):
    from mirto.menu import ask_methods

    cards = [dict(id=i, name=i.upper(), short="") for i in ("a", "b", "c")]

    def choose(*answers):
        left = iter(answers)
        monkeypatch.setattr("builtins.input", lambda _: next(left))
        return ask_methods(cards, further=1)

    assert choose("all") == ["a", "b"] and " C " not in capsys.readouterr().out
    assert choose("more", "all") == ["all"] and " C " in capsys.readouterr().out
    assert choose("4", "0", "", "2, A 2") == ["b", "a"]


def test_training_prepares_scans_that_are_not_ready(atlas_scan, tmp_path, monkeypatch):
    from mirto import strega_cli, train_strega
    from mirto.inference import infer

    monkeypatch.setattr(infer, "make_tissue_maps", lambda cases, output: None)  # FAST takes minutes
    used = []
    monkeypatch.setattr(train_strega, "train", lambda data, *_: used.append(data) or 0)
    healthy, network = tmp_path / "healthy", tmp_path / "network"
    healthy.mkdir()
    (healthy / "a.nii.gz").symlink_to(atlas_scan)

    def start(data, code):
        with pytest.raises(SystemExit) as e:
            strega_cli.main(["train", "--data", str(data), "--preprocessed", "--output", str(network), "--device", "cpu"])
        assert e.value.code == code

    start(healthy, 2)  # one scan is too few, and nothing half done is left for the next start
    assert not (network / "prepared_scans").exists()
    (healthy / "b.nii.gz").symlink_to(atlas_scan)
    start(healthy, 0)
    start(healthy, 0)  # an interrupted training goes on with the same prepared scans
    start(network / "prepared_scans", 0)
    assert used == [network / "prepared_scans"] * 3
    assert len(train_strega.prepared_folders(used[0])) == 2


@pytest.mark.parametrize(("answer", "end"), [("n", ""), ("", ""), ("y", " --preprocessed")])
def test_strega_menu_asks_whether_the_scans_are_ready(answer, end, tmp_path, monkeypatch, capsys):
    from mirto.menu import strega_menu

    answers = iter(["3", str(tmp_path), answer, "net", "n", "q"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert strega_menu() == 0
    assert f"strega train --data {tmp_path} --output net{end}\n" in capsys.readouterr().out


def test_menus_offer_fine_tuning(tmp_path, monkeypatch, capsys):
    from mirto import menu

    monkeypatch.setattr(menu, "methods", lambda: {"madad": dict(id="madad", name="MAD-AD", short="")})
    answers = iter(["3", "1", str(tmp_path), "n", "y", "y", "net", "n", "q"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert menu.menu() == 0
    assert f"mirto finetune --method madad --data {tmp_path} --lora --output net\n" in capsys.readouterr().out
    answers = iter(["2", "y", "n", str(tmp_path), "n", "net", "n", "q"])
    assert menu.strega_menu() == 0
    assert f"strega finetune --data {tmp_path} --output net\n" in capsys.readouterr().out
