"""Encodes all descriptions once: python -m experiments.encode_text [encoder ...]"""
import sys

import numpy as np

from hazard_signals.data import read_csv
from hazard_signals.encoders import text_encoder
from hazard_signals.prompts import ENCODERS, PROMPTS, TEXT, descriptions


def main():
    for encoder in sys.argv[1:] or ENCODERS:
        encode, folder = text_encoder(encoder), TEXT / encoder
        folder.mkdir(parents=True, exist_ok=True)
        rows = descriptions()
        np.savez(folder / "descriptions.npz", prompt_id=np.array(list(rows)), emb=encode([r["text"] for r in rows.values()]))
        family = "siglip2" if encoder.startswith("siglip2") else "clip"
        for seed in (0, 1, 2):
            words = read_csv(PROMPTS / f"unrelated/{family}_{seed}.csv")
            np.savez(folder / f"unrelated_{seed}.npz", prompt_id=np.array([r["prompt_id"] for r in words]),
                     emb=encode([r["text"] for r in words]))
        print(encoder, "done")


if __name__ == "__main__":
    main()
