"""Multiverse analysis of a method comparison: flip shares, variance shares, rank agreement
and the paired subject bootstrap.

A *universe* is one complete set of analysis choices. The input of most functions is an array of
metric values with one dimension per choice (the *axes*, named by the caller) and one dimension
for the methods, e.g. ``(threshold, budget, aggregation, metric, method)``. No cohort size,
number of methods or number of levels is fixed.

Two values closer than :data:`TIE` are a tie.
"""

import numpy as np

TIE = 1e-9


# ---------------------------------------------------------------- flip shares
def flip_share(differences, tie=TIE):
    """Share of universes in which a pair of methods changes order.

    ``differences`` holds the paired differences of the two methods, one per universe. The
    result is ``(min(#positive, #negative) + 0.5 * #ties) / #universes``.
    """
    d = np.asarray(differences, float)
    tied = np.abs(d) < tie
    n_above = int(((d > 0) & ~tied).sum())
    n_below = int(((d < 0) & ~tied).sum())
    return float((min(n_above, n_below) + 0.5 * tied.sum()) / d.size)


def flip_shares(values, methods, method_axis=-1, tie=TIE):
    """Flip share of every pair of methods.

    Universes in which any method has a non-finite value are left out for all pairs.

    Returns ``(shares, largest)`` where ``shares`` maps ``(method_a, method_b)`` to its flip
    share and ``largest`` is the maximum over the pairs.
    """
    y = _method_last(values, methods, method_axis).reshape(-1, len(methods))
    y = y[np.isfinite(y).all(1)]
    shares = {}
    for i in range(len(methods)):
        for j in range(i + 1, len(methods)):
            shares[(methods[i], methods[j])] = flip_share(y[:, i] - y[:, j], tie)
    return shares, max(shares.values())


# ---------------------------------------------------------------- variance shares
def variance_shares(values, axis_names, method_axis=-1):
    """Split the variance of a balanced full factorial between methods and analysis axes.

    ``values`` has one dimension per name in ``axis_names`` plus the method dimension at
    ``method_axis``. Sums of squares are computed from marginal means. Axes with one level are
    skipped.

    Returns
    -------
    dict with
        ``method_share``: main effect of the method;
        ``axis_share``: sum over axes of the axis main effect and its interaction with method;
        ``remainder_share``: everything else (interactions between axes);
        ``per_axis``: ``{name: (main_effect_share, method_interaction_share)}``.
    """
    y = np.moveaxis(np.asarray(values, float), method_axis, -1)
    k = y.ndim - 1
    if len(axis_names) != k:
        raise ValueError(f"expected {k} axis names, got {len(axis_names)}")
    if not np.isfinite(y).all():
        raise ValueError("the variance decomposition needs a finite, balanced factorial")
    mu = y.mean()
    size = y.size
    total = float(((y - mu) ** 2).sum()) or float("nan")  # no variance at all: shares are undefined
    by_method = y.mean(axis=tuple(range(k)))
    ss_method = size / len(by_method) * float(((by_method - mu) ** 2).sum())
    per_axis = {}
    for ax in range(k):
        if y.shape[ax] == 1:
            continue
        other = tuple(i for i in range(k) if i != ax)
        by_axis = y.mean(axis=other + (k,))
        by_both = y.mean(axis=other)
        ss_axis = size / len(by_axis) * float(((by_axis - mu) ** 2).sum())
        inter = by_both - by_axis[:, None] - by_method[None, :] + mu
        ss_inter = size / by_both.size * float((inter**2).sum())
        per_axis[axis_names[ax]] = (ss_axis / total, ss_inter / total)
    axis_share = sum(a + b for a, b in per_axis.values())
    return dict(method_share=ss_method / total, axis_share=axis_share,
                remainder_share=1.0 - ss_method / total - axis_share, per_axis=per_axis)


# ---------------------------------------------------------------- agreement with a reference universe
def kendall_tau_b(values, reference, tie=TIE):
    """Kendall's tau-b between the method ordering of each universe and a reference ordering.

    ``values`` is ``(n_universes, n_methods)`` and ``reference`` is ``(n_methods,)``. The result
    is ``nan`` for a universe (or reference) in which all methods tie.
    """
    x = np.asarray(values, float)
    ref = np.asarray(reference, float)
    k = x.shape[1]
    pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]

    def sign(d):
        return np.where(np.abs(d) < tie, 0, np.sign(d))

    sx = np.stack([sign(x[:, i] - x[:, j]) for i, j in pairs], 1)
    sr = np.array([sign(ref[i] - ref[j]) for i, j in pairs])
    n0 = len(pairs)
    num = (sx * sr).sum(1)
    den = np.sqrt((n0 - (sx == 0).sum(1)) * (n0 - (sr == 0).sum()))
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def universe_index(axis_names, levels, choice):
    """Index tuple of the universe given by ``choice`` (``{axis name: level}``)."""
    return tuple(list(levels[i]).index(choice[name]) for i, name in enumerate(axis_names))


# ---------------------------------------------------------------- paired subject bootstrap
def subject_resamples(n_subjects, n_boot, seed):
    """Index matrix ``(n_boot, n_subjects)`` of subjects drawn with replacement.

    Use the same matrix for every quantity, so that comparisons stay paired.
    """
    return np.random.default_rng(seed).integers(0, n_subjects, (n_boot, n_subjects))


def percentile_interval(replicates, level=0.95):
    """Percentile interval of bootstrap replicates, ignoring non-finite values.

    Returns ``(nan, nan)`` if no replicate is finite.
    """
    d = np.asarray(replicates, float)
    d = d[np.isfinite(d)]
    if not d.size:
        return float("nan"), float("nan")
    tail = 50.0 * (1.0 - level)
    return float(np.percentile(d, tail)), float(np.percentile(d, 100.0 - tail))


def bootstrap_p(estimate, replicates):
    """Two-sided add-one bootstrap p-value of a difference against zero."""
    d = np.asarray(replicates, float)
    if estimate > 0:
        return float(min(1.0, 2 * (1 + np.sum(d <= 0)) / (len(d) + 1)))
    if estimate < 0:
        return float(min(1.0, 2 * (1 + np.sum(d >= 0)) / (len(d) + 1)))
    return 1.0


def holm(p_values):
    """Holm step-down adjusted p-values of one family."""
    p = np.asarray(p_values, float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(np.minimum(1.0, (m - np.arange(m)) * p[order]))
    out = np.empty(m)
    out[order] = adjusted
    return out


def _method_last(values, methods, method_axis):
    y = np.moveaxis(np.asarray(values, float), method_axis, -1)
    if y.shape[-1] != len(methods):
        raise ValueError(f"the method axis has {y.shape[-1]} entries, {len(methods)} names were given")
    return y
