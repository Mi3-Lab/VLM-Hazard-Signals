"""Fixed similarity, logistic regression, and MLPs on single frames (Table II, and rows A and B of Table V).

python -m experiments.frame_level [--encoders ...] [--inputs ...] [--workers N]
"""
import argparse

import numpy as np

from experiments.common import (RESULTS, average, cached_json, features, parallel, save_scores, threshold_and_test,
                                write_csv)
from hazard_signals import mlp
from hazard_signals.data import table
from hazard_signals.metrics import average_precision
from hazard_signals.prompts import ENCODERS, fixed_similarity

INPUTS = ("visual", "random", "generic", "unrelated", "hazard")
REGULARIZATION = (0.01, 0.1, 1.0, 10.0)


def setting(encoder, name):
    """Hyperparameters from five grouped folds of the training videos. The vocabulary banks reuse those of `hazard`."""
    source = "hazard" if name.startswith("vocabulary") else name
    train = table("train")
    return cached_json(f"settings/frame_{encoder}_{source}", lambda: mlp.cross_validate(
        features(encoder, source, "train"), train.target["action"], train.fold))


def row(encoder, method, seed, val, test):
    threshold, metrics = threshold_and_test(val, test)
    save_scores(f"frame/{encoder}/{method}/seed{seed}", val=val, test=test, threshold=threshold)
    return dict(encoder=encoder, method=method, seed=seed) | metrics


def mlp_job(encoder, name, seed):
    s = setting(encoder, name)
    score, *_ = mlp.fit(features(encoder, name, "train", seed), table("train").target["action"], seed, s)
    return row(encoder, f"{name}_mlp", seed, *(score(features(encoder, name, x, seed)) for x in ("val", "test")))


def logistic_job(encoder):
    from sklearn.linear_model import LogisticRegression
    x, train = features(encoder, "hazard", "train"), table("train")
    y, fold = train.target["action"], train.fold

    def fitted(rows, c):
        scaler = mlp.Scaler(x[rows])
        model = LogisticRegression(C=c, solver="newton-cholesky", max_iter=5000, tol=1e-6)
        model.fit(scaler(x[rows]).astype(np.float64), y[rows])
        return lambda new: model.decision_function(scaler(new).astype(np.float64))

    ap = {c: np.mean([average_precision(y[fold == f], fitted(fold != f, c)(x[fold == f])) for f in range(mlp.FOLDS)])
          for c in REGULARIZATION}
    score = fitted(np.ones(len(y), bool), max(ap, key=lambda c: (ap[c], -c)))
    return row(encoder, "hazard_lr", 0, *(score(features(encoder, "hazard", s)) for s in ("val", "test")))


def fixed_job(encoder):
    return row(encoder, "fixed_similarity", 0,
               *(fixed_similarity(features(encoder, "hazard", s)) for s in ("val", "test")))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--encoders", nargs="+", default=ENCODERS)
    p.add_argument("--inputs", nargs="+", default=INPUTS)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    text = [e for e in a.encoders if e in ENCODERS]
    inputs = {e: a.inputs if e in ENCODERS else ["visual"] for e in a.encoders}
    parallel(setting, [(e, i) for e in a.encoders for i in inputs[e]], a.workers)
    rows = parallel(mlp_job, [(e, i, s) for e in a.encoders for i in inputs[e] for s in mlp.SEEDS], a.workers)
    if "hazard" in a.inputs:
        rows += [job(e) for e in text for job in (fixed_job, logistic_job)]
    summary = average(rows, ("encoder", "method"))
    for e in a.encoders:
        write_csv(RESULTS / f"frame_level/{e}.csv", [r for r in summary if r["encoder"] == e])
    for r in summary:
        print(f"{r['encoder']:24s}{r['method']:20s} AP {r['ap_action']:.3f}  Action vs. Appearance {r['auroc_relevance']:.3f}")


if __name__ == "__main__":
    main()
