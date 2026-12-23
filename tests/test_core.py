"""Geometry, calibration, reading and preprocessing, without weights, FSL or GPU."""
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest

from mirto.core import calibration, geometry, io, preprocess

N = 120
X, Y, Z = 90, 140, 70  # centre of a ball in the volume (240, 240, N) that a method is given


def ball(shape, centre, radius):
    grid = np.ogrid[tuple(slice(n) for n in shape)]
    return sum((g - c) ** 2 / r**2 for g, c, r in zip(grid, centre, radius)) <= 1


def resized(volume, side=256):
    """(x, y, z) to slices first, every slice resized in plane."""
    from scipy.ndimage import zoom

    return zoom(volume.astype(np.float32), (side / volume.shape[0], side / volume.shape[1], 1), order=1, grid_mode=True, mode="nearest").transpose(2, 0, 1)


def as_bank(method, volume, brain):
    """The volume as the map of a method that marks exactly what is in it."""
    ids, start = np.arange(N), (N - 100) // 2
    if method == "strega":
        return SimpleNamespace(maps=np.pad(volume.astype(np.float32), ((8, 8), (8, 8), (0, 0))).transpose(2, 0, 1), slice_ids=ids, brain=None)
    if method == "scrd4ad":
        return SimpleNamespace(maps=resized(volume)[24:96], slice_ids=ids[24:96], brain=None)
    if method == "reflect":
        turn = lambda v: np.rot90(resized(v[::-1]), axes=(1, 2)).copy()  # noqa: E731
        return SimpleNamespace(maps=turn(volume), slice_ids=ids, brain=turn(brain) > 0.5)
    if method in ("uccd", "cddpm"):
        maps = resized(volume[24:216, 24:216, start : start + 100])[::2]
        return SimpleNamespace(maps=maps if method == "uccd" else maps.transpose(1, 2, 0), slice_ids=None, brain=None)
    return SimpleNamespace(maps=resized(volume), slice_ids=ids, brain=None)


@pytest.mark.parametrize("method", ["anomalydino", "dinomaly2", "madad", "scrd4ad", "strega", "reflect", "uccd", "cddpm", "itermask3d"])
def test_every_map_comes_back_to_its_place(method):
    brain = ball((240, 240, N), (120, 125, 60), (75, 90, 59))
    lesion = ball((240, 240, N), (X, Y, Z), (12, 9, 8))
    amap, valid = geometry.to_common_grid(method, as_bank(method, lesion, brain), brain, z0=10)
    found = np.argwhere(amap > 0.5).mean(0)
    assert np.abs(found - [X, Y, Z + 10]).max() < 1.5
    assert valid[X, Y, Z + 10] and not valid[0, 0, 0]


def test_calibration_gives_the_quantiles_of_a_normal_distribution(tmp_path):
    rng = np.random.default_rng(0)
    maps = [(rng.exponential(size=(60, 60, 60)), np.ones((60, 60, 60), bool)) for _ in range(3)]
    cuts = calibration.fit("x", maps, tmp_path)
    z = calibration.calibrate("x", *maps[0], tmp_path)
    assert abs(np.median(z)) < 0.02 and abs(z.std() - 1) < 0.02
    volume = np.mean([(calibration.calibrate("x", m, v, tmp_path) > cuts["20"]).sum() / 1000 for m, v in maps])
    assert abs(volume - 20) < 0.5
    assert cuts["5"] > cuts["10"] > cuts["20"] > cuts["40"]


def test_values_outside_the_field_of_view_are_not_a_number():
    valid = np.zeros((10, 10, 10), bool)
    valid[2:8] = True
    z = calibration.calibrate("reflect", np.random.default_rng(0).random((10, 10, 10)), valid)
    assert np.isnan(z[~valid]).all() and np.isfinite(z[valid]).all()


@pytest.mark.parametrize("data, text", [
    (np.zeros((60, 60, 40)), "empty"),
    (np.where(np.indices((100, 100, 60))[0] < 50, -1000, 40), "CT"),
    (np.random.default_rng(0).random((60, 60, 5)), "whole head"),
    (np.random.default_rng(0).random((60, 60, 40, 3)), "3-D"),
])  # fmt: skip
def test_unusable_scans_are_refused_with_a_reason(tmp_path, data, text):
    nib.save(nib.Nifti1Image(data.astype(np.float32), np.diag([3, 3, 3, 1.0])), tmp_path / "a.nii.gz")
    with pytest.raises(io.InputError, match=text):
        io.load_scan(tmp_path / "a.nii.gz")


def test_missing_and_broken_files(tmp_path):
    with pytest.raises(io.InputError, match="--bind"):
        io.load_scan(tmp_path / "none.nii.gz")
    (tmp_path / "b.nii.gz").write_bytes(b"not a scan")
    with pytest.raises(io.InputError, match="cannot be read"):
        io.load_scan(tmp_path / "b.nii.gz")


def test_prepared_scan_passes_the_checks_and_a_turned_one_does_not(atlas_scan):
    good = preprocess.check(preprocess.already_prepared(io.load_scan(atlas_scan)), True)
    assert not good.problems and not good.warnings and good.qc["atlas_overlap"] == 1
    image = nib.load(atlas_scan)
    wrong = nib.Nifti1Image(np.asarray(image.dataobj)[:, ::-1].astype(np.float32), image.affine)  # nose at the back
    assert any("orientation" in p for p in preprocess.check(preprocess.already_prepared(wrong), True).problems)


@pytest.mark.parametrize("axes", ["LPS", "RAS", "PIR"])
def test_maps_return_to_the_original_voxels_in_any_orientation(atlas_scan, axes):
    image = preprocess.oriented(io.load_scan(atlas_scan), axes)
    p = preprocess.already_prepared(image)
    assert np.allclose(preprocess.back_to_native(p.t2, p), np.asarray(image.dataobj), atol=1)


def test_running_order_puts_inputs_first(monkeypatch):
    from mirto import registry

    known = {"a": dict(id="a", name="A"), "b": dict(id="b", name="B", uses=["a", "c"]), "c": dict(id="c", name="C", uses=["a"])}
    monkeypatch.setattr(registry, "methods", lambda: known)
    assert [c["id"] for c in registry.with_inputs([known["b"], known["a"]])] == ["a", "c", "b"]
    with pytest.raises(io.InputError):
        registry.with_inputs([dict(id="d", name="D", uses=["missing"])])


def test_maps_on_the_common_grid_are_kept():
    brain = np.zeros((240, 240, 20), bool)
    brain[50:60, 70:90] = True
    maps = np.full((20, 240, 240), np.nan, np.float32)
    maps[:, 50:60, 70:80] = 3
    amap, valid = geometry.to_common_grid("anything", SimpleNamespace(maps=maps), brain, 5)
    assert valid.sum() == 10 * 10 * 20 and (amap[valid] == 3).all() and valid[55, 75, 5] and not valid[55, 85, 5]


def test_a_network_that_learnt_nothing_is_not_calibrated(tmp_path):
    brain = np.ones((20, 20, 20), bool)
    with pytest.raises(io.InputError):
        calibration.fit("strega", [(np.zeros(brain.shape, np.float32), brain)] * 2, tmp_path)
    assert not (tmp_path / "thresholds.json").exists()
