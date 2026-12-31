# 2COOOL-ActiveHazard

Temporal annotations for 639 dashcam clips of the [2COOOL benchmark](https://doi.org/10.1109/WACVW68408.2026.00194). The videos are not included. Obtain them from the 2COOOL authors and place them in `data/videos/` as `<number>.mp4`, or set `HAZARD_VIDEOS`.

## Labels

`annotations/labels.json` holds the intervals of every clip:

```json
"1.mp4": {"annotator": "annotator #1", "alert": [[0, 74]], "appearance": [], "action": [[146, 208], [281, 292]]}
```

| Label | Meaning |
|---|---|
| Alert | A specific warning sign that could develop into a hazard |
| Appearance | A hazard or crash is visible, but the ego vehicle can continue normally |
| Action | The ego vehicle must change speed or direction beyond ordinary driving, or is itself in a collision or losing control |

- Frames are numbered from zero. The first number of an interval is included, the second is not.
- Intervals can overlap. A frame then takes the strongest label: Action, then Appearance, then Alert.
- Three annotators labeled separate sets of clips, following `annotations/annotator_guide.pdf`. The guide counts both endpoints and also asks for hazard categories and sizes, which are not part of this release.

## Splits and timing

- `splits/splits.csv`: 383 training, 128 validation, and 128 test clips. Clips from the same source video share a `source_group` and never appear in two splits. `fold` is the cross-validation fold of a training clip.
- `splits/excluded_videos.csv`: the 22 clips of the original 661 that we left out, either unsuitable or duplicates.
- `timestamps.npz`: presentation time of every frame in seconds. The detectors see one frame every 0.1 s, always the most recent one.
- `video_info.csv`: size, frame rate, and number of frames.

Eight clips were trimmed. `first_source_frame` gives the position of our frame 0 in the original clip, and the code applies it. We also zoomed 295, cropped 296, and rotated 657 by 180 degrees. The exact zoom and crop were not recorded, so embeddings of these clips can differ slightly from ours.

## Hazard categories

The experiments that withhold a hazard category need the category of every interval, which we do not release here. To run them with your own categories, write `annotations/categories.json` with one list per interval, in the order of `labels.json`:

```json
"1.mp4": {"alert": [["pedestrian"]], "appearance": [], "action": [["motorist"], ["animal"]]}
```

The code uses the names `animal`, `pedestrian`, `road_debris`, `bicycles`, `airborne_falling`, and `low_visibility`. Other names are ignored.
