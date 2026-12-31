# Results

All detection results are for the 128 test clips unless noted otherwise. `_low` and `_high` are the limits of 95% intervals from 10,000 bootstrap resamples of source videos. Classifiers are averaged over three seeds.

| File | Content |
|---|---|
| `table2_frame_level.csv` | Frame-level detectors for four encoders |
| `table3_temporal.csv` | Smoothing, GRU, and TCN. A positive delay means a later response than the Frame MLP |
| `alarm_budget.csv` | Frame MLP when alarms are limited to 5% of negative time on validation |
| `table4_category_extension.csv` | Withheld categories, with every control |
| `update_parameters.csv` | Selected λ and β, with the changes measured on the training folds |
| `fig3ab_real_examples.csv` | 1 to 20, or all, annotated videos of the withheld category |
| `fig3c_synthetic_pairs.csv`, `synthetic_pairs_comparisons.csv` | Synthetic pairs, for all 50 and for the 40 accepted by the automated review |
| `table5_alternative_models.csv` | All image-only, contrastive, and generative models, with three prompts for the generative ones |
| `generative_history.csv`, `cosmos_reasoning.csv` | One or two seconds of history, and reasoning before the answer |
| `vocabulary_size.csv` | AP with 24 to 480 descriptions |
| `planned_comparisons.csv` | The 112 planned comparisons in 14 families, with Holm correction within each family and across all |

`embedded/` holds the measurements on NVIDIA Thor, AGX Orin, and Orin Nano, made on validation clips with the clock and power settings each device already had:

| File | Content |
|---|---|
| `table6_latency_power_memory.csv` | Latency by stage, throughput, power, and memory |
| `table6_deadlines.csv` | Replay at 10 Hz and at the recorded rate. Dropped frames count as missed |
| `long_runs.csv` | Sustained replay |
| `desktop_agreement.csv` | Device scores of one seed against the desktop scores of the same seed |
| `vocabulary_size.csv` | Time to compare one image with 24 to 480 descriptions |
| `simulated_delay_10hz.csv` | Effect of the measured latency on the test events. This is a simulation, with desktop scores of one seed |

Power covers three supply rails on AGX Orin and the module input on Orin Nano, so compare it only within a device. It was not available on Thor.
