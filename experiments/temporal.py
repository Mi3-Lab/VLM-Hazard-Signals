"""Smoothing, GRU, and TCN over one second of features (Table III). Run frame_level first.

python -m experiments.temporal [--encoders ...] [--inputs ...] [--workers N]
"""
import argparse

import numpy as np

from experiments.common import (RESULTS, average, cached_json, features, load_scores, parallel, save_scores,
                                threshold_and_test, write_csv)
from hazard_signals import mlp, temporal
from hazard_signals.data import table
from hazard_signals.metrics import average_precision, event_records, paired_delay


def time_constant(encoder, name):
    """Smoothing constant with the highest mean AP on the held-out training folds."""
    def compute():
        s, x, t = cached_json(f"settings/frame_{encoder}_{name}", None), features(encoder, name, "train"), table("train")
        y, ap = t.target["action"], {tau: [] for tau in temporal.TIME_CONSTANTS}
        for f in range(mlp.FOLDS):
            fit, out = t.fold != f, t.fold == f
            scaler = mlp.Scaler(x[fit])
            held_out = scaler(x[out])
            net, *_ = mlp.train(scaler(x[fit]), y[fit], 0, s["lr"], s["weight_decay"], mlp.MAX_EPOCHS, (held_out, y[out]))
            p = temporal.sigmoid(mlp.predict(net, held_out))
            starts = np.append(True, t.video[out][1:] != t.video[out][:-1])
            for tau in ap:
                ap[tau].append(average_precision(y[out], temporal.moving_average(p, t.time[out], starts, tau)))
        return max(ap, key=lambda tau: (np.mean(ap[tau]), -tau))
    return cached_json(f"settings/ema_{encoder}_{name}", compute)


def setting(encoder, name, kind):
    t = table("train")
    return cached_json(f"settings/{kind}_{encoder}_{name}", lambda: temporal.cross_validate(
        kind, features(encoder, name, "train"), t.target["action"], t.fold, t.starts))


def job(encoder, name, method, seed):
    frame = load_scores(f"frame/{encoder}/{name}_mlp/seed{seed}")
    if method == "mlp":
        scores = {s: frame[s] for s in ("val", "test")}
    elif method == "ema":
        tau = time_constant(encoder, name)
        scores = {s: temporal.moving_average(temporal.sigmoid(frame[s]), table(s).time, table(s).starts, tau)
                  for s in ("val", "test")}
    else:
        t = table("train")
        model = temporal.fit(method, features(encoder, name, "train", seed), t.target["action"], t.starts, seed,
                             setting(encoder, name, method))
        scores = {s: model(features(encoder, name, s, seed), table(s).starts) for s in ("val", "test")}
    threshold, metrics = threshold_and_test(scores["val"], scores["test"])
    save_scores(f"temporal/{encoder}/{name}/{method}/seed{seed}", threshold=threshold, **scores)
    test = table("test")
    delay = paired_delay(event_records(test, scores["test"] >= threshold), event_records(test, frame["test"] >= frame["threshold"]))
    return dict(encoder=encoder, input=name, method=method, seed=seed) | metrics | dict(delay_minus_frame_mlp=delay)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--encoders", nargs="+", default=["mobileclip2-s2", "siglip2-giant-opt"])
    p.add_argument("--inputs", nargs="+", default=["hazard", "visual", "random"])
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    pairs = [(e, i) for e in a.encoders for i in a.inputs]
    parallel(time_constant, pairs, a.workers)
    parallel(setting, [(*q, k) for q in pairs for k in ("gru", "tcn")], a.workers)
    rows = parallel(job, [(*q, m, s) for q in pairs for m in ("mlp", "ema", "gru", "tcn") for s in mlp.SEEDS], a.workers)
    write_csv(RESULTS / "temporal.csv", average(rows, ("encoder", "input", "method")))
    for r in average(rows, ("encoder", "input", "method")):
        print(f"{r['encoder']:18s}{r['input']:8s}{r['method']:5s} AP {r['ap_action']:.3f}  onset recall {r['onset_recall']:.3f}  "
              f"false starts/min {r['false_starts']:.1f}  negative time {r['negative_time']:.3f}  delay {r['delay_minus_frame_mlp']:+.3f} s")


if __name__ == "__main__":
    main()
