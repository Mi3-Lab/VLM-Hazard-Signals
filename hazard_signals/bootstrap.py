"""Paired bootstrap over source videos and Holm's correction."""
import numpy as np

REPLICATES, SEED = 10_000, 20261224


def draws(n_groups, replicates=REPLICATES, seed=SEED):
    """How often each source group appears in each resample. Use the same draws for every method."""
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups) for _ in range(replicates)])


def bootstrap_ap(y, score, group, counts, chunk=250):
    """Average precision in every resample. Groups are numbered in sorted order."""
    names, g = np.unique(group, return_inverse=True)
    if counts.shape[1] != len(names):
        raise ValueError("the draws were made for another number of groups")
    keep = np.asarray(y) >= 0
    y, s, g = np.asarray(y)[keep] == 1, np.asarray(score, float)[keep], g[keep]
    order = np.argsort(-s, kind="stable")
    y, s, g = y[order], s[order], g[order]
    last = np.append(np.flatnonzero(np.diff(s)), len(s) - 1)
    out = []
    for i in range(0, len(counts), chunk):
        w = counts[i:i + chunk][:, g].astype(float)
        tp, n = np.cumsum(w * y, 1)[:, last], np.cumsum(w, 1)[:, last]
        positives = tp[:, -1:]
        gain = np.diff(tp, axis=1, prepend=0)
        with np.errstate(all="ignore"):
            out.append((gain * tp / np.maximum(n, 1)).sum(1) / positives[:, 0])
    return np.concatenate(out)


def interval(x, level=0.95):
    x = np.asarray(x, float)
    return tuple(float(q) for q in np.quantile(x[np.isfinite(x)], [(1 - level) / 2, (1 + level) / 2]))


def p_value(difference):
    """Two-sided bootstrap p-value of a difference."""
    d = np.asarray(difference, float)
    d = d[np.isfinite(d)]
    return float(min(1.0, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (len(d) + 1)))


def holm(p):
    """Adjusted p-values, in the order given."""
    p = np.asarray(p, float)
    order = np.argsort(p, kind="stable")
    adjusted = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty(len(p))
    out[order] = np.minimum(adjusted, 1.0)
    return out
