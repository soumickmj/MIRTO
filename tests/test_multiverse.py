"""Multiverse estimators on small cases with known answers."""

import numpy as np
import pytest

from mirto.evaluation import multiverse as mv


def test_flip_share_counts_ties_as_one_half():
    # 3 universes above, 1 below, 1 tie: (1 + 0.5) / 5
    assert mv.flip_share([0.1, 0.2, 0.3, -0.1, 0.0]) == pytest.approx(0.3)
    assert mv.flip_share([1e-12, -1e-12]) == pytest.approx(0.5)
    assert mv.flip_share([0.1, 0.2]) == 0.0


def test_flip_shares_over_pairs_and_axes():
    # methods a > b in three universes of four; c always last
    values = np.array([[[0.9, 0.5, 0.1], [0.8, 0.5, 0.1]], [[0.7, 0.5, 0.1], [0.4, 0.5, 0.1]]])
    shares, largest = mv.flip_shares(values, ["a", "b", "c"])
    assert shares[("a", "b")] == pytest.approx(0.25)
    assert shares[("a", "c")] == 0.0
    assert largest == pytest.approx(0.25)
    moved, _ = mv.flip_shares(np.moveaxis(values, -1, 0), ["a", "b", "c"], method_axis=0)
    assert moved == shares


def test_variance_shares_of_additive_design():
    method = np.array([0.0, 2.0])  # sum of squares per cell 1
    axis = np.array([0.0, 4.0])  # sum of squares per cell 4
    values = method[None, :] + axis[:, None]
    out = mv.variance_shares(values, ["threshold"])
    assert out["method_share"] == pytest.approx(0.2)
    assert out["axis_share"] == pytest.approx(0.8)
    assert out["remainder_share"] == pytest.approx(0.0)
    assert out["per_axis"]["threshold"] == pytest.approx((0.8, 0.0))


def test_variance_shares_pure_interaction_and_remainder():
    sign = np.array([-1.0, 1.0])
    out = mv.variance_shares(sign[:, None] * sign[None, :], ["budget"])
    assert out["per_axis"]["budget"] == pytest.approx((0.0, 1.0))
    # an interaction between two axes belongs to neither the method nor a single axis
    values = np.repeat((sign[:, None] * sign[None, :])[:, :, None], 2, axis=2)
    out = mv.variance_shares(values, ["x", "y"])
    assert out["method_share"] == pytest.approx(0.0)
    assert out["remainder_share"] == pytest.approx(1.0)


def test_variance_shares_rejects_bad_input():
    with pytest.raises(ValueError):
        mv.variance_shares(np.zeros((2, 2)), ["a", "b"])
    with pytest.raises(ValueError):
        mv.variance_shares(np.array([[np.nan, 1.0], [0.0, 1.0]]), ["a"])


def test_kendall_tau_b():
    ref = [3.0, 2.0, 1.0]
    tau = mv.kendall_tau_b([[9, 8, 7], [1, 2, 3], [2, 2, 1], [1, 1, 1]], ref)
    assert tau[0] == pytest.approx(1.0)
    assert tau[1] == pytest.approx(-1.0)
    assert tau[2] == pytest.approx(2 / np.sqrt(2 * 3))
    assert np.isnan(tau[3])


def test_universe_index():
    assert mv.universe_index(["a", "b"], [["x", "y"], [5, 10, 20]], {"a": "y", "b": 20}) == (1, 2)


def test_subject_resamples_are_reproducible():
    a = mv.subject_resamples(7, 50, seed=3)
    assert a.shape == (50, 7)
    assert a.min() >= 0 and a.max() < 7
    assert np.array_equal(a, mv.subject_resamples(7, 50, seed=3))


def test_interval_p_value_and_holm():
    assert mv.percentile_interval(np.r_[np.arange(101), np.nan]) == pytest.approx((2.5, 97.5))
    assert mv.bootstrap_p(1.0, np.ones(99)) == pytest.approx(0.02)
    assert mv.bootstrap_p(-1.0, -np.ones(99)) == pytest.approx(0.02)
    assert mv.bootstrap_p(0.0, np.ones(99)) == 1.0
    assert mv.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_degenerate_inputs_give_nan():
    assert np.isnan(mv.variance_shares(np.ones((2, 2)), ["a"])["method_share"])
    assert np.isnan(mv.percentile_interval([np.nan])).all()
