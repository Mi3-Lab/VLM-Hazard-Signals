"""Adds K annotated videos of the withheld category (Fig. 3a and 3b). Run category_extension first.

python -m experiments.real_examples [--encoders ...] [--targets ...] [--workers N]
"""
import argparse

import numpy as np

from experiments.category_extension import evaluate, inputs, setting
from experiments.common import RESULTS, average, load_scores, parallel, write_csv
from hazard_signals import mlp
from hazard_signals import withholding as W
from hazard_signals.data import table

SIZES, DRAWS, SEED = (0, 1, 3, 5, 10, 20, "all"), range(20), 20270201
METHODS = ("original", "refit_named", "visual", "refit_random", "refit_generic")


def ordering(target, draw):
    pool = W.example_videos(target)
    order = np.random.default_rng([SEED, list(W.TARGETS).index(target), draw]).permutation(len(pool))
    return [pool[i] for i in order]


def training_rows(target, k, draw):
    """Familiar footage and every frame of the first K videos of one random ordering."""
    added = W.example_videos(target) if k == "all" else ordering(target, draw)[:k]
    return ~W.contains(target, "train") | np.isin(table("train").video, added)


def job(encoder, target, method, k, draw):
    rows, y, out = training_rows(target, k, draw), table("train").target["action"], []
    for seed in mlp.SEEDS:
        source = "visual" if method == "visual" else "original"
        threshold = float(load_scores(f"extension/{encoder}/{target}/{source}/seed{seed}")["threshold"])
        score, *_ = mlp.fit(inputs(encoder, target, method, "train", seed)[rows], y[rows], seed, setting(encoder, target, method))
        out.append(dict(encoder=encoder, target=target, method=method, videos=k, draw=draw, seed=seed)
                   | evaluate(target, score(inputs(encoder, target, method, "test", seed)), threshold))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--encoders", nargs="+", default=["mobileclip2-s2", "siglip2-giant-opt"])
    p.add_argument("--targets", nargs="+", default=list(W.TARGETS))
    p.add_argument("--methods", nargs="+", default=METHODS)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    jobs = [(e, t, m, k, d) for e in a.encoders for t in a.targets for m in a.methods for k in SIZES
            for d in (DRAWS if k not in (0, "all") else [0])]
    rows = [r for part in parallel(job, jobs, a.workers) for r in part]
    write_csv(RESULTS / "real_examples.csv", average(average(rows, ("encoder", "target", "method", "videos", "draw")),
                                                     ("encoder", "target", "method", "videos")))


if __name__ == "__main__":
    main()
