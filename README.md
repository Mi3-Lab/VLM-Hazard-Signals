# Extending Active Hazard Detection in Mixed Traffic with Frozen Contrastive Vision-Language Models

Angel Martinez-Sanchez, Maitrayee Keskar, Shashank Shriram, and Ross Greer. Mi3 Lab, University of California, Merced.

This repository contains the 2COOOL-ActiveHazard annotations, the hazard descriptions, the code of the experiments, and the results reported in the paper. The annotations mark when the ego vehicle has to respond to a hazard, when that need ends, and which visible incidents never require a response.

| Folder | Content |
|---|---|
| [`data/`](data) | Alert, Appearance, and Action intervals of 639 clips, annotator guide, splits, and frame times |
| [`prompts/`](prompts) | Hazard descriptions, control texts, and the questions for the generative models |
| [`synthetic/`](synthetic) | Prompts and review outcome of the 50 matched synthetic pairs |
| `configs/` | Exact model checkpoints |
| `hazard_signals/` | Labels, metrics, bootstrap, encoders, classifiers, and the additive update |
| `experiments/` | One script per experiment |
| [`results/`](results) | The numbers behind every table and figure |

## Setup

Python 3.10 and a CUDA GPU:

```bash
pip install -r requirements.txt
python -m pytest tests
```

The videos are not included. Obtain them from the authors of 2COOOL and place them in `data/videos/` (see [`data/README.md`](data/README.md)). Embeddings, trained models, and scores are written to `outputs/`.

## Running the experiments

Run these from the repository root, in this order. Each script selects hyperparameters on the training folds, thresholds on validation, and then evaluates the test set.

```bash
python -m experiments.encode_text
python -m experiments.extract_embeddings
```

| Command | Paper |
|---|---|
| `python -m experiments.frame_level` | Table II |
| `python -m experiments.temporal` | Table III |
| `python -m experiments.category_extension` | Table IV |
| `python -m experiments.real_examples` | Fig. 3(a), (b) |
| `python -m experiments.synthetic_pairs embed`, then `train` | Fig. 3(c) |
| `python -m experiments.extract_embeddings dinov2-vitg14`, then `python -m experiments.frame_level --encoders dinov2-vitg14` | Table V, panel A |
| `python -m experiments.generative score qwen3-vl-8b`, then `evaluate` | Table V, panel C, and history |
| `python -m experiments.generative reason`, then `evaluate` | Reasoning with Cosmos3-Edge |
| [`experiments/embedded`](experiments/embedded) | Table VI |

`configs/` lists the names of all encoders and generative models. The generative models need a newer version of Transformers, so install `requirements-generative.txt` in a separate environment.

`category_extension`, `real_examples`, and `synthetic_pairs` need the hazard category of every interval. The released labels contain only the Alert, Appearance, and Action intervals; [`data/README.md`](data/README.md) describes the file these scripts expect.

## Additive update

The update extends a trained detector to a hazard that can be described but not yet shown. With the detector's score `z` and the mean similarity `u` of a frame to the 20 new descriptions, standardized on familiar training footage, the new score is

```
z + λ · max(0, u − β)
```

`λ` and `β` are selected on training folds only, with Cyclist, Airborne, and Low Visibility as stand-ins for the new category. After the first evaluation, we judged the original search too coarse and widened it. This repository contains the wider search, which the paper reports. The selected values are in [`results/update_parameters.csv`](results/update_parameters.csv).

## Citation

See [`CITATION.cff`](CITATION.cff). Please also cite [2COOOL](https://doi.org/10.1109/WACVW68408.2026.00194) if you use the annotations.

## License

[AGPL-3.0](LICENSE). The 2COOOL videos and the pretrained models have their own licenses.
