"""Shared by the experiment scripts: input features, saved scores, and parallel jobs."""
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from hazard_signals import OUTPUTS
from hazard_signals import prompts as P
from hazard_signals.data import embeddings, table, write_csv
from hazard_signals.metrics import best_f1_threshold, evaluate

RESULTS = OUTPUTS / "results"


def features(encoder, name, split, seed=0):
    """Input of a classifier: `visual`, `random`, `unrelated`, or the similarities to a bank in prompts/banks.json."""
    v = embeddings(encoder, split)
    if name == "visual":
        return v
    if name == "random":
        text = P.random_matrix(encoder, v.shape[1], seed)
    elif name == "unrelated":
        text = P.unrelated_matrix(encoder, seed)
    else:
        text = P.text_matrix(encoder, name)
    return P.similarity(v, text)


def save_scores(name, **arrays):
    path = OUTPUTS / "scores" / f"{name}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_scores(name):
    with np.load(OUTPUTS / "scores" / f"{name}.npz") as z:
        return {k: z[k] for k in z.files}


def saved(name):
    return (OUTPUTS / "scores" / f"{name}.npz").exists()


def cached_json(name, compute):
    """Reads outputs/<name>.json or computes and stores it."""
    path = OUTPUTS / f"{name}.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(compute(), indent=1))
    return json.loads(path.read_text())


def threshold_and_test(val_score, test_score):
    """The threshold with the highest F1 on validation is applied unchanged to the test set."""
    threshold = best_f1_threshold(table("val").target["action"], val_score)
    return threshold, evaluate(table("test"), test_score, threshold)


def average(rows, keys):
    """Mean over seeds of every numeric column, one row per combination of `keys`."""
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    numeric = [k for k in rows[0] if k not in keys and k != "seed"]
    return [dict(zip(keys, g)) | {c: float(np.nanmean([r[c] for r in L])) for c in numeric} for g, L in groups.items()]


def parallel(function, jobs, workers):
    if workers == 1:
        return [function(*j) for j in jobs]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        return list(pool.map(function, *zip(*jobs)))
