"""Reads the frames of the 10 Hz observations from the 2COOOL videos."""
import os
from pathlib import Path

import cv2
from PIL import Image

from .data import DATA, read_csv, table, videos

VIDEOS = Path(os.environ.get("HAZARD_VIDEOS", DATA / "videos"))


def first_frame(video, n_frames):
    """Offset of our frame 0 in the file. It is not zero when an original 2COOOL clip was trimmed for the dataset."""
    info = next(r for r in read_csv(DATA / "video_info.csv") if r["video"] == video)
    return 0 if n_frames == int(info["frames"]) else int(info["first_source_frame"])


def read_frames(video, frames):
    """Yields (frame number, RGB image) for increasing frame numbers, decoding the file in order."""
    capture = cv2.VideoCapture(str(VIDEOS / video))
    if not capture.isOpened():
        raise FileNotFoundError(VIDEOS / video)
    offset, position = first_frame(video, int(capture.get(cv2.CAP_PROP_FRAME_COUNT))), 0
    for frame in frames:
        while position < frame + offset:
            if not capture.grab():
                raise EOFError(f"{video}: frame {frame} is missing")
            position += 1
        ok, image = capture.read()
        position += 1
        if not ok:
            raise EOFError(f"{video}: frame {frame} is missing")
        yield int(frame), Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    capture.release()


def observations(split, hz=10):
    """Yields (video, frame numbers) for every video of a split."""
    t = table(split, hz)
    for video in videos(split):
        yield video, t.frame[t.video == video]
