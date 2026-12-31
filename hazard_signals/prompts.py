"""Descriptions, text matrices, and the fixed similarity score."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import OUTPUTS, ROOT
from .data import read_csv

PROMPTS = ROOT / "prompts"
TEXT = OUTPUTS / "text"
ENCODERS = ("clip-b16-openai", "mobileclip2-s2", "siglip2-base", "siglip2-giant-opt")


@lru_cache(1)
def descriptions():
    """{prompt id: row of prompts/descriptions.csv}"""
    return {r["prompt_id"]: r for r in read_csv(PROMPTS / "descriptions.csv")}


@lru_cache(1)
def banks():
    """{bank name: ordered prompt ids}

    hazard                 240 descriptions, 20 for each of the 12 groups
    generic                240 generic driving descriptions
    without_<CATEGORY>     the 220 that remain when a category is withheld
    named_<CATEGORY>       the 20 of the withheld category
    generic_<CATEGORY>     20 generic descriptions in their place
    vocabulary_<N>_<SEED>  nested banks of 24, 120, 240, or 480 descriptions
    """
    return json.loads((PROMPTS / "banks.json").read_text())


@lru_cache(None)
def _text(encoder, name):
    with np.load(TEXT / encoder / f"{name}.npz") as z:
        return {p: e for p, e in zip(z["prompt_id"].tolist(), z["emb"])}


def text_matrix(encoder, bank):
    """One unit row per description, from experiments/encode_text.py."""
    rows = _text(encoder, "descriptions")
    return np.stack([rows[p] for p in banks()[bank]])


def unrelated_matrix(encoder, seed):
    """Random words with the same number of tokens as the hazard descriptions they replace."""
    rows = _text(encoder, f"unrelated_{seed}")
    return np.stack([rows[p] for p in banks()["hazard"]])


def random_matrix(encoder, dim, seed, n=240):
    """Gaussian directions of unit length."""
    x = np.random.default_rng([seed, 7919, ENCODERS.index(encoder)]).standard_normal((n, dim))
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def similarity(image, text):
    return np.asarray(image, np.float32) @ np.asarray(text, np.float32).T


def fixed_similarity(s, bank="hazard"):
    """Largest difference between the mean hazardous and mean benign similarity over the groups."""
    ids = banks()[bank]
    group = np.array([i.split("_C")[0] for i in ids])
    hazardous = np.array([i.endswith("_H") for i in ids])
    s = np.asarray(s, np.float64)
    return np.stack([s[:, (group == g) & hazardous].mean(1) - s[:, (group == g) & ~hazardous].mean(1)
                     for g in dict.fromkeys(group)], 1).max(1)
