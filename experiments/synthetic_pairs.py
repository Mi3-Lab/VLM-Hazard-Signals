"""Trains with matched synthetic images and tests on real footage (Fig. 3c). Run category_extension first.

python -m experiments.synthetic_pairs embed             encodes synthetic/images/<scenario>_<condition>.webp
python -m experiments.synthetic_pairs train [--accepted-only] [--encoders ...] [--workers N]
"""
import argparse

import numpy as np

from experiments.category_extension import evaluate, inputs, setting
from experiments.common import RESULTS, average, load_scores, parallel, save_scores, write_csv
from experiments.real_examples import training_rows
from hazard_signals import ROOT, mlp
from hazard_signals import prompts as P
from hazard_signals import withholding as W
from hazard_signals.data import read_csv, table

TARGETS, SEED, DRAWS = ("ANIMAL", "PEDESTRIAN"), 20270401, range(20)
CONDITIONS = {"pairs": (5, 10, "all"), "half_reversed": (10,), "other_category": (10,), "one_copy": (10,), "with_5_videos": (10,)}
METHODS = ("original", "refit_named", "visual")


def images(accepted_only=False):
    """Two rows per pair, in the order in which the images were generated."""
    out = []
    for r in sorted(read_csv(ROOT / "synthetic/pairs.csv"), key=lambda r: r["scenario_id"]):
        if accepted_only and r["automated_review"] != "accepted":
            continue
        first = r["first_condition"]
        for condition in (first, "benign" if first == "hazardous" else "hazardous"):
            out.append(r | dict(condition=condition, label=int(condition == "hazardous")))
    return out


def ordering(category, draw, accepted_only):
    """Draw 0 is the fixed order of pairs.csv; the others are random permutations."""
    rows = [r for r in images(accepted_only) if r["category"] == category and r["label"]]
    ids = [r["scenario_id"] for r in sorted(rows, key=lambda r: int(r["rank"]))]
    if draw == 0:
        return ids
    return [ids[i] for i in np.random.default_rng([SEED, TARGETS.index(category), draw]).permutation(len(ids))]


def copies(target):
    """Each image is repeated so that one pair weighs as much as an average real video of the category."""
    pool = W.example_videos(target)
    return round(np.isin(table("train").video, pool).sum() / len(pool) / 2)


def synthetic_rows(encoder, target, method, condition, n, draw, accepted_only):
    category = next(t for t in TARGETS if t != target) if condition == "other_category" else target
    order = ordering(category, draw, accepted_only)
    chosen = order if n == "all" else order[:n]
    reversed_ = set()
    if condition == "half_reversed":
        rng = np.random.default_rng([SEED, 9, TARGETS.index(target), draw])
        reversed_ = set(rng.permutation(chosen)[:len(chosen) // 2].tolist())
    everything = images()
    rows = [i for i, r in enumerate(everything) if r["scenario_id"] in chosen]
    y = np.array([everything[i]["label"] ^ (everything[i]["scenario_id"] in reversed_) for i in rows])
    x = load_scores(f"synthetic/{encoder}")["emb"][rows]
    if method != "visual":
        bank = P.banks()[f"without_{target}"] + (P.banks()[f"named_{target}"] if method == "refit_named" else [])
        text = P._text(encoder, "descriptions")
        x = P.similarity(x, np.stack([text[i] for i in bank]))
    times = 1 if condition == "one_copy" else copies(target)
    return np.repeat(x, times, 0), np.repeat(y, times)


def job(encoder, target, method, condition, n, draw, accepted_only):
    rows = training_rows(target, 5 if condition == "with_5_videos" else 0, draw)
    x_new, y_new = synthetic_rows(encoder, target, method, condition, n, draw, accepted_only)
    x = np.concatenate([inputs(encoder, target, method, "train")[rows], x_new])
    y = np.concatenate([table("train").target["action"][rows], y_new])
    out = []
    for seed in mlp.SEEDS:
        source = "visual" if method == "visual" else "original"
        threshold = float(load_scores(f"extension/{encoder}/{target}/{source}/seed{seed}")["threshold"])
        score, *_ = mlp.fit(x, y, seed, setting(encoder, target, method))
        out.append(dict(encoder=encoder, target=target, method=method, condition=condition, pairs=n, draw=draw, seed=seed)
                   | evaluate(target, score(inputs(encoder, target, method, "test")), threshold))
    return out


def embed(encoders):
    import torch
    from PIL import Image
    from hazard_signals.encoders import image_encoder
    for encoder in encoders:
        transform, encode = image_encoder(encoder)
        files = [ROOT / f"synthetic/images/{r['scenario_id']}_{r['condition']}.webp" for r in images()]
        pixels = [transform(Image.open(f).convert("RGB")) for f in files]
        save_scores(f"synthetic/{encoder}", emb=np.concatenate([encode(torch.stack(pixels[i:i + 16])) for i in range(0, len(pixels), 16)]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["embed", "train"])
    p.add_argument("--encoders", nargs="+", default=["mobileclip2-s2", "siglip2-giant-opt"])
    p.add_argument("--accepted-only", action="store_true", help="only the 40 pairs that the automated review accepted")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.command == "embed":
        return embed(a.encoders)
    jobs = [(e, t, m, c, n, d, a.accepted_only) for e in a.encoders for t in TARGETS for m in METHODS
            for c, sizes in CONDITIONS.items() for n in sizes for d in (DRAWS if n != "all" else [0])]
    rows = [r for part in parallel(job, jobs, a.workers) for r in part]
    keys = ("encoder", "target", "method", "condition", "pairs")
    write_csv(RESULTS / f"synthetic_pairs{'_accepted' if a.accepted_only else ''}.csv", average(average(rows, (*keys, "draw")), keys))


if __name__ == "__main__":
    main()
