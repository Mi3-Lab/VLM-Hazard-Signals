"""Encodes the 10 Hz frames of every video: python -m experiments.extract_embeddings [encoder ...]

Finished videos are skipped, so an interrupted run can be continued.
"""
import sys

import numpy as np
import torch

from hazard_signals.data import EMBEDDINGS
from hazard_signals.encoders import image_encoder
from hazard_signals.prompts import ENCODERS
from hazard_signals.video import observations, read_frames

BATCH = 32


def main():
    for encoder in sys.argv[1:] or ENCODERS:
        transform, encode = image_encoder(encoder)
        folder = EMBEDDINGS / encoder
        folder.mkdir(parents=True, exist_ok=True)
        for split in ("train", "val", "test"):
            for video, frames in observations(split):
                path = folder / f"{video[:-4]}.npz"
                if path.exists():
                    continue
                pixels = [transform(image) for _, image in read_frames(video, frames)]
                emb = np.concatenate([encode(torch.stack(pixels[i:i + BATCH])) for i in range(0, len(pixels), BATCH)])
                np.savez(path, frame_idx=frames, emb=emb)
            print(encoder, split, "done", flush=True)


if __name__ == "__main__":
    main()
