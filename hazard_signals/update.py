"""Additive update: extends a trained detector to a new category without retraining it."""
import numpy as np

LAMBDAS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 10, 20)
BETAS = (0, 0.1, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 3, 3.5, 4, 5, 10, 30)
GRID = [(0.0, 0.0)] + [(float(l), float(b)) for l in LAMBDAS for b in BETAS]
MAX_AP_DROP, MAX_NEGATIVE_TIME, MAX_FALSE_STARTS = 0.01, 0.01, 1.0


def evidence(similarity, mean, std):
    """Mean similarity to the 20 descriptions of the category, standardized on familiar training frames."""
    return (np.asarray(similarity, np.float64).mean(1) - mean) / max(std, 1e-8)


def additive_update(logit, u, lam, beta):
    return logit + lam * np.maximum(0.0, u - beta)


def select(rows):
    """(lambda, beta) with the highest mean AP gain on the proxy categories within the limits on familiar footage.

    rows: one dict per pair of GRID, in the same order, with `gain` and the changes `ap`, `negative_time`,
    and `false_starts` on familiar footage. The first row is the detector without an update.
    """
    eps = 1e-12
    allowed = [r for r in rows if r["ap"] >= -MAX_AP_DROP - eps and r["negative_time"] <= MAX_NEGATIVE_TIME + eps
               and r["false_starts"] <= MAX_FALSE_STARTS + eps and (r["lambda"] == 0 or round(r["gain"], 9) > 0)]
    best = max(allowed, key=lambda r: (round(r["gain"], 9), -r["lambda"], r["beta"]))
    return best["lambda"], best["beta"]
