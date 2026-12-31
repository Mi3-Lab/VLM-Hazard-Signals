"""Extends a detector to a withheld hazard category without examples (Table IV).

python -m experiments.category_extension [--encoders ...] [--targets ...] [--workers N]

For each category: train the original detector on familiar footage, select lambda and beta on the training folds
with Cyclist, Airborne, and Low Visibility as stand-ins, then compare the update with refitted and visual MLPs.
Needs data/annotations/categories.json.
"""
import argparse

import numpy as np

from experiments.common import RESULTS, average, cached_json, features, load_scores, parallel, save_scores, write_csv
from hazard_signals import mlp
from hazard_signals import prompts as P
from hazard_signals import withholding as W
from hazard_signals.data import embeddings, table
from hazard_signals.metrics import (activation_starts, average_precision, best_f1_threshold, event_metrics,
                                    event_records, false_activations)
from hazard_signals.update import GRID, additive_update, evidence, select

SOURCES = ("named", "generic", "random")


def extension(encoder, target, source, split, seed=0):
    """Similarities to the 20 new descriptions, or to what replaces them in a control."""
    v = embeddings(encoder, split)
    text = P.random_matrix(encoder, v.shape[1], seed)[220:] if source == "random" else P.text_matrix(encoder, f"{source}_{target}")
    return P.similarity(v, text)


def inputs(encoder, target, method, split, seed=0):
    """original: 220 similarities. refit_<source>: those plus 20 new ones. visual: the embedding."""
    if method == "visual":
        return features(encoder, "visual", split)
    x = features(encoder, f"without_{target}", split)
    return x if method == "original" else np.concatenate([x, extension(encoder, target, method.split("_")[1], split, seed)], 1)


def setting(encoder, target, method):
    """Refitted detectors reuse the setting of the original one."""
    method = "visual" if method == "visual" else "original"
    t, familiar = table("train"), ~W.contains(target, "train")
    return cached_json(f"settings/withheld_{target}_{encoder}_{method}", lambda: mlp.cross_validate(
        inputs(encoder, target, method, "train")[familiar], t.target["action"][familiar], t.fold[familiar]))


# ---- selection of lambda and beta on training footage only

def proxy_fold(encoder, target, proxy, fold):
    """Trains a detector that knows neither category and scores the held-out fold."""
    t = table("train")
    y, usable = t.target["action"], ~W.contains(target, "train")
    ids = P.banks()[f"without_{target}"]
    own = np.array([i.split("_C")[0] == proxy for i in ids])
    base = features(encoder, f"without_{target}", "train")
    x = base[:, ~own]
    fit = usable & ~W.contains(proxy, "train") & (t.fold != fold)
    out = np.flatnonzero(usable & (t.fold == fold))
    inner = [f for f in range(mlp.FOLDS) if f != fold]
    s = mlp.cross_validate(x[fit], y[fit], t.fold[fit], inner)
    held_y, held_z = [], []
    for f in inner:
        a, b = fit & (t.fold != f), fit & (t.fold == f)
        score, *_ = mlp.fit(x[a], y[a], 0, s)
        held_y.append(y[b])
        held_z.append(score(x[b]))
    threshold = best_f1_threshold(np.concatenate(held_y), np.concatenate(held_z))
    score, *_ = mlp.fit(x[fit], y[fit], 0, s)
    signal = base[:, own].astype(np.float64).mean(1)
    u = evidence(base[out][:, own], signal[fit].mean(), signal[fit].std())
    save_scores(f"proxy/{encoder}/{target}/{proxy}/fold{fold}", rows=out, score=score(x[out]), u=u, threshold=threshold)


def grid_rows(encoder, target):
    """Gain on the proxy categories and change on familiar footage for every pair of the grid."""
    t, n = table("train"), len(table("train"))
    folds = {p: [load_scores(f"proxy/{encoder}/{target}/{p}/fold{f}") for f in range(mlp.FOLDS)] for p in W.PROXIES}
    data = {}
    for p, parts in folds.items():
        rows = np.concatenate([q["rows"] for q in parts])
        z, u, h = (np.full(n, np.nan) for _ in range(3))
        z[rows], u[rows] = np.concatenate([q["score"] for q in parts]), np.concatenate([q["u"] for q in parts])
        h[rows] = np.concatenate([np.full(len(q["rows"]), q["threshold"]) for q in parts])
        seen = np.zeros(n, bool)
        seen[rows] = True
        data[p] = z, u, h, np.where(seen, W.target_labels(p, "train"), -1), \
            np.where(seen & ~W.contains(p, "train"), t.target["action"], -1)
    out = []
    for lam, beta in GRID:
        gains, ys, zs, starts, alarm, seconds = [], [], [], 0, 0.0, 0.0
        for z, u, h, y_target, y_familiar in data.values():
            new = additive_update(z, u, lam, beta)
            gains.append(average_precision(y_target, new))
            keep, negative = y_familiar >= 0, y_familiar == 0
            ys.append(y_familiar[keep])
            zs.append(new[keep])
            active = keep & (np.nan_to_num(new - h, nan=-1) >= 0)
            starts += int((activation_starts(t, active) & negative).sum())
            alarm += t.weight[active & negative].sum()
            seconds += t.weight[negative].sum()
        out.append({"lambda": lam, "beta": beta, "gain": np.mean(gains), "ap": average_precision(np.concatenate(ys), np.concatenate(zs)),
                    "negative_time": alarm / seconds, "false_starts": starts / (seconds / 60)})
    base = dict(out[0])
    return [r | {k: float(r[k] - base[k]) for k in ("gain", "ap", "negative_time", "false_starts")} for r in out]


def selected_pair(encoder, target):
    return cached_json(f"settings/update_{target}_{encoder}", lambda: select(grid_rows(encoder, target)))


# ---- comparison on the test set

def evaluate(target, score, threshold, split="test"):
    t, active = table(split), score >= threshold
    familiar = W.familiar_labels(target, split)
    events = event_metrics(event_records(t, active, W.target_events(target, split)))
    return dict(target_ap=average_precision(W.target_labels(target, split), score),
                familiar_ap=average_precision(familiar, score)) \
        | {f"target_{k}": v for k, v in events.items()} | {f"familiar_{k}": v for k, v in false_activations(t, active, familiar).items()}


def familiar_threshold(target, val_score):
    return best_f1_threshold(W.familiar_labels(target, "val"), val_score)


def test_job(encoder, target, seed):
    y, familiar, out, scores = table("train").target["action"], ~W.contains(target, "train"), [], {}
    for method in ("original", "refit_named", "refit_generic", "refit_random", "visual"):
        s = setting(encoder, target, method)
        score, *_ = mlp.fit(inputs(encoder, target, method, "train", seed)[familiar], y[familiar], seed, s)
        scores[method] = {x: score(inputs(encoder, target, method, x, seed)) for x in ("val", "test")}
    lam, beta = selected_pair(encoder, target)
    for source in SOURCES:
        signal = extension(encoder, target, source, "train", seed)[familiar].astype(np.float64).mean(1)
        u = evidence(extension(encoder, target, source, "test", seed), signal.mean(), signal.std())
        scores[f"update_{source}"] = dict(test=additive_update(scores["original"]["test"], u, lam, beta))
    thresholds = {m: familiar_threshold(target, scores[m]["val"]) for m in ("original", "visual")}
    for method, s in scores.items():
        threshold = thresholds["visual" if method == "visual" else "original"]
        save_scores(f"extension/{encoder}/{target}/{method}/seed{seed}", threshold=threshold, **s)
        out.append(dict(encoder=encoder, target=target, method=method, seed=seed) | evaluate(target, s["test"], threshold))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--encoders", nargs="+", default=["mobileclip2-s2", "siglip2-giant-opt"])
    p.add_argument("--targets", nargs="+", default=list(W.TARGETS))
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    pairs = [(e, t) for e in a.encoders for t in a.targets]
    parallel(setting, [(*q, m) for q in pairs for m in ("original", "visual")], a.workers)
    parallel(proxy_fold, [(*q, c, f) for q in pairs for c in W.PROXIES for f in range(mlp.FOLDS)], a.workers)
    for q in pairs:
        print(*q, "lambda, beta =", selected_pair(*q))
    rows = [r for part in parallel(test_job, [(*q, s) for q in pairs for s in mlp.SEEDS], a.workers) for r in part]
    summary = average(rows, ("encoder", "target", "method"))
    write_csv(RESULTS / "category_extension.csv", summary)
    for r in summary:
        print(f"{r['encoder']:18s}{r['target']:11s}{r['method']:15s} target AP {r['target_ap']:.3f}  familiar AP {r['familiar_ap']:.3f}")


if __name__ == "__main__":
    main()
