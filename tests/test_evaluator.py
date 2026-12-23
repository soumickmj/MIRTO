"""Evaluator tests. Each named counterexample fails the gate it is designed to break."""

import numpy as np
import pytest
from scipy.ndimage import binary_erosion

from mirto.evaluation import evaluator as ev


def blob(shape=(20, 40, 40), c=(10, 15, 15), r=5, label=1):
    a = np.zeros(shape, np.int16)
    z, y, x = np.ogrid[: shape[0], : shape[1], : shape[2]]
    a[((z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2) <= r * r] = label
    return a


# ---------------------------------------------------------------- primitives
def test_auroc_midrank_on_ties():
    assert ev.auroc([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5, abs=1e-12)
    # ordinal ranks would give 1.0 on the all-tied case above
    assert ev.auroc([0, 1], [0.0, 1.0]) == pytest.approx(1.0, abs=1e-12)


def test_auprc_collapses_tied_scores():
    assert ev.auprc([1, 0, 1, 0], [1.0, 1.0, 1.0, 1.0]) == pytest.approx(0.5, abs=1e-12)


# ---------------------------------------------------------------- counterexample 1: orientation
def test_g1_rejects_flip_and_d4_names_it():
    # an LR-flipped map keeps its shape and fails only on location
    gt = blob(c=(10, 15, 10))
    flip = gt[:, :, ::-1].copy()
    assert ev.g1_registration(gt, gt, (2.0, 1.0, 1.0))["ok"]
    r = ev.g1_registration(flip, gt, (2.0, 1.0, 1.0))
    assert not r["ok"]
    assert r["centroid_mm"] > 3.0
    ident = np.full(20, 0.80)
    scan = {"flip_lr": np.full(20, 0.86), "z_off_2": np.full(20, 0.79)}
    assert ev.d4_transform_scan(ident, scan)["best"] == "flip_lr"


# ---------------------------------------------------------------- counterexample 2: voxel volume
def test_declared_vs_true_volume():
    true_mm3 = 1.0 * (256.0 / 240.0) ** 2
    chk = ev.voxel_volume_check(1.0, true_mm3)
    assert not chk["ok"]
    assert chk["ratio"] == pytest.approx(1.1378, abs=5e-5)
    assert ev.burden_cm3(20000, true_mm3) / ev.burden_cm3(20000, 1.0) == pytest.approx(1.1378, abs=5e-5)


# ---------------------------------------------------------------- counterexample 3: inflated reference
def test_dice_waiver_only_when_declared():
    # a dilated reference covers the ground truth but is not the ground truth
    gt = blob(r=5)
    big = blob(r=7)
    r = ev.g1_registration(big, gt, (2.0, 1.0, 1.0), inflated=False)
    assert not r["ok"]
    assert r["coverage"] >= 0.95
    assert r["dice"] < 0.95
    assert ev.g1_registration(big, gt, (2.0, 1.0, 1.0), inflated=True)["ok"]


# ---------------------------------------------------------------- counterexample 4: sub-floor denominator
def test_denominators_differ():
    size = np.array([10, 12, 15, 20, 900, 1200, 1500, 2000, 2500, 3000])
    hit = np.array([0, 0, 0, 0, 1, 1, 0, 1, 0, 0], bool)
    assert ev.all_component_sensitivity(hit) == pytest.approx(0.30, abs=1e-12)
    assert ev.above_floor_sensitivity(hit, size, 50) == pytest.approx(0.50, abs=1e-12)


# ---------------------------------------------------------------- counterexample 5: test-set calibration
def test_overlap_raises():
    with pytest.raises(ValueError):
        ev.assert_disjoint(["s1", "s2", "s3"], ["s3", "s4"])
    assert ev.assert_disjoint(["s1", "s2"], ["s3", "s4"])


def test_crc_bound_is_conservative():
    lam = np.linspace(0, 1, 101)
    loss = np.clip(1.0 - lam[None, :] - 0.02, 0, 1) * np.ones((24, 1))
    assert ev.crc(lam, loss, alpha=0.20) is not None
    assert ev.crc(lam, np.ones((24, 101)), alpha=0.20) is None


def test_rcps_ucb_exceeds_point_estimate():
    assert ev.binomial_ucb(2, 24, 0.10) > 2 / 24.0


# ---------------------------------------------------------------- counterexample 6: component budgets
def test_budget_respected_and_purity_rule():
    kept, used = ev.select_components_under_budget([100, 200, 300, 400], [0.9, 0.1, 0.5, 0.7], 600)
    assert used <= 600
    assert 0 in kept
    assert 1 not in kept
    T, P, G = 400.0, 1000.0, 800.0  # Dice = 0.444, Dice / 2 = 0.222
    assert ev.m4_add_raises_dice(T, P, G, 0.30)
    assert not ev.m4_add_raises_dice(T, P, G, 0.15)


def test_m4_identity_matches_recomputed_dice():
    T, P, G, t, p = 400.0, 1000.0, 800.0, 30.0, 200.0
    expected = 2.0 * (T - t) / (P - p + G) - 2.0 * T / (P + G)
    assert ev.m4_delta_dice_delete(T, P, G, t, p) == pytest.approx(expected, abs=1e-12)
    assert ev.m4_sign_rule(T, P, G, t, p) == 1.0  # purity 0.15 < Dice / 2, so deleting helps


# ---------------------------------------------------------------- counterexample 7: matched Dice
def test_subset_dice():
    # a prediction inside the reference gives Dice = 2r / (1 + r), never r
    gt = blob(r=6)
    pred = (blob(r=6) > 0) & (np.arange(gt.size).reshape(gt.shape) % 5 < 2)
    r = pred.sum() / float((gt > 0).sum())
    assert ev.dice(pred, gt > 0) == pytest.approx(ev.matched_dice_ratio(r), abs=1e-12)
    assert ev.matched_dice_ratio(0.4) != pytest.approx(0.4, abs=1e-3)


# ---------------------------------------------------------------- gates
def test_g2():
    assert ev.g2_reference_identity({"a": "x", "b": "x"}, "x")["ok"]
    assert not ev.g2_reference_identity({"a": "x", "b": "y"}, "x")["ok"]


def test_g3():
    assert ev.g3_split_disjoint(["t1", "t2"], ["v1"], ["h1"])["ok"]
    assert not ev.g3_split_disjoint(["t1", "v1"], ["v1"], [])["ok"]


def test_g4():
    good = [dict(method="m", rule="official", arm=a, tau=t, auroc=0.8, auprc=0.3)
            for a in ("raw", "hyst+p1") for t in (0.4, 0.5)]
    assert ev.g4_threshold_invariance(good)["ok"]
    bad = good + [dict(method="m", rule="official", arm="raw", tau=0.6, auroc=0.81, auprc=0.3)]
    assert not ev.g4_threshold_invariance(bad)["ok"]


def test_g5():
    assert ev.g5_dice_identity([50], [100], [100], [0.5])["ok"]
    assert not ev.g5_dice_identity([50], [100], [100], [0.52])["ok"]


def test_g6():
    assert ev.g6_bijection([(1, 1), (2, 2)], 2)["ok"]
    assert not ev.g6_bijection([(1, 1), (2, 1)])["ok"]  # two components, one lesion
    assert not ev.g6_bijection([(1, 1), (2, 2)], 3)["ok"]  # hit count disagrees


def test_matching_is_bijective():
    gt = blob(c=(10, 12, 12), r=4, label=1) + blob(c=(10, 28, 28), r=4, label=2)
    pr = blob(c=(10, 12, 13), r=4, label=1) + blob(c=(10, 28, 29), r=4, label=2)
    m = ev.match_components(pr, gt, 0.10)
    assert ev.g6_bijection([(a, b) for a, b, _ in m])["ok"]
    assert len(m) == 2


# ---------------------------------------------------------------- diagnostics
def test_d3_and_d5():
    assert ev.d3_anti_location([0.4, 0.6, 0.45, 0.7]) == pytest.approx(0.5, abs=1e-12)
    rng = np.random.default_rng(20260922)
    for _ in range(200):
        a, b, c = (rng.random((8, 8, 8)) > 0.5 for _ in range(3))
        assert ev.d5_jaccard_bound(a, b, c)["ok"]


def test_d1_detects_destroyed_ranking():
    rng = np.random.default_rng(1)
    x = rng.random(50)
    assert ev.d1_rank_stability(x, x + 1e-9 * rng.random(50)) > 0.99
    assert abs(ev.d1_rank_stability(x, rng.random(50))) < 0.5


# ---------------------------------------------------------------- covariate-adjusted AROC
def test_stratification_removes_a_pure_size_effect():
    # the score carries no lesion information within a stratum; only brain size differs
    rng = np.random.default_rng(7)
    y = np.r_[np.ones(60, bool), np.zeros(60, bool)]
    st = np.r_[np.zeros(30), np.ones(30), np.zeros(30), np.ones(30)].astype(int)
    s = st + 0.01 * rng.random(120)
    assert abs(ev.aroc_stratified(y, s, st) - 0.5) < 0.12


def test_matched_placement_value():
    assert ev.aroc_matched([1.0], [[0.0, 0.5, 2.0]]) == pytest.approx(2 / 3.0, abs=1e-12)


# ---------------------------------------------------------------- registration gate G1'
# synthetic 40 x 64 x 64 volume with a sphere of radius 6, off centre laterally (axis 2)
def sphere(r=6.0, shape=(40, 64, 64), c=(20, 32, 44)):
    z, y, x = np.ogrid[: shape[0], : shape[1], : shape[2]]
    return (z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2 <= r * r


def shift_z(volume, dz):
    out = np.zeros_like(volume)
    if dz > 0:
        out[dz:] = volume[:-dz]
    else:
        out[:dz] = volume[-dz:]
    return out


@pytest.fixture
def ref():
    return sphere()


def test_g1_prime_identity_passes(ref):
    r = ev.g1_prime(ref.copy(), ref)
    assert r["passed"]
    assert r["dice_fov"] == pytest.approx(1.0)


def test_g1_prime_cohort_flag_iia(ref):
    assert not ev.g1_prime(ref.copy(), ref, cohort_best_is_applied=False)["passed"]


def test_g1_prime_flip_axis2_fails_iib(ref):
    r = ev.g1_prime(ref[:, :, ::-1].copy(), ref)
    assert not r["pass_iib"]
    assert not r["passed"]


def test_g1_prime_transpose_fails_iib(ref):
    r = ev.g1_prime(ref.transpose(0, 2, 1).copy(), ref)
    assert not r["pass_iib"]
    assert not r["passed"]


def test_g1_prime_offset_of_two_slices_fails_iib(ref):
    r = ev.g1_prime(shift_z(ref, 2), ref)
    assert r["pass_i"]
    assert not r["pass_iib"]
    assert not r["passed"]


def test_g1_prime_field_of_view_cut_passes(ref):
    frac = np.array([ref[:k].sum() for k in range(ref.shape[0] + 1)]) / ref.sum()
    k = int(np.argmin(np.abs(frac - 0.60)))
    fov = np.zeros_like(ref)
    fov[:k] = True
    r = ev.g1_prime(ref.copy(), ref, fov)
    assert r["passed"]
    assert r["fov_tumour_frac"] == pytest.approx(0.60, abs=0.08)


def test_g1_prime_erosion_of_small_lesion_fails_only_the_floor(ref):
    # one voxel of erosion at radius 6 keeps about 58 % of the volume (Dice about 0.73):
    # (i) and (ii-b) pass, the 0.85 floor does not
    r = ev.g1_prime(binary_erosion(ref), ref)
    assert r["pass_i"]
    assert r["pass_iib"]
    assert not r["pass_iii"]


def test_g1_prime_erosion_of_large_lesion_passes():
    c = sphere(r=12.0, c=(20, 32, 40))
    r = ev.g1_prime(binary_erosion(c), c)
    assert r["passed"]
    assert r["dice_fov"] < 1.0


def test_g1_prime_dilation_passes_and_is_reported(ref):
    r = ev.g1_prime(sphere(r=6.0 * 1.2 ** (1 / 3)), ref)
    assert r["passed"]
    assert 1.1 < r["vol_ratio"] < 1.3
    assert r["dice_fov"] < 1.0
