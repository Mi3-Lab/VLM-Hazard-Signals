# Matched synthetic pairs

`pairs.csv` holds the 25 Animal and 25 Pedestrian scenarios. For each scenario, `first_prompt` generates an image in the `first_condition` (hazardous or benign), and `edit_prompt` moves only the subject to create the other condition.

- Claude Opus 5.6 wrote the prompts. The images were generated and edited with Nano Banana 3.
- An automated review by Claude compared every pair with its prompts. Failed generations were repeated at most once with the same prompts. `automated_review` gives the outcome: 40 pairs were accepted. We kept the other ten, and later inspected and accepted all 50 ourselves, knowing the intended conditions. There was no independent human review.
- `rank` is the fixed order in which pairs are added in the first draw.

The images are not included. To rerun the experiment, generate them from the prompts and save each pair as `images/<scenario_id>_hazardous.webp` and `images/<scenario_id>_benign.webp`.
