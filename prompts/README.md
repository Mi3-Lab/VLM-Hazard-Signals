# Descriptions

`descriptions.csv` holds every description with its group, circumstance, and polarity. `banks.json` lists which descriptions, in which order, form the input of each experiment:

| Bank | Content |
|---|---|
| `hazard` | 240 descriptions: 12 groups, each with 10 hazardous and 10 benign descriptions |
| `generic` | 240 driving descriptions that name no hazard category |
| `without_<CATEGORY>` | the 220 descriptions that remain when a category is withheld |
| `named_<CATEGORY>` | the 20 descriptions of the withheld category |
| `generic_<CATEGORY>` | 20 generic descriptions used in their place as a control |
| `vocabulary_<N>_<SEED>` | nested banks of 24, 120, 240, and 480 descriptions |

When a category is withheld, descriptions in other groups that mention it are replaced as well. `unrelated/` holds random words with the same number of tokens as each hazard description, for the CLIP and SigLIP2 tokenizers and three seeds. `vlm/` holds the questions for the generative models.

## How the descriptions were written

A language model (Claude Opus 5.6) wrote the descriptions from our instructions, before any detector was evaluated with them. The instructions were:

- **Definition.** An active hazard requires a change in the speed or direction of the ego vehicle beyond ordinary driving, including a collision or a loss of control. Curves, hills, congestion, crosswalk yielding, nighttime driving, and predictable shared roads are not hazards by themselves.
- **Groups.** General Driving, Accident/Collision, Motorist, Pedestrian, Cyclist, Animal, Road Debris, Airborne, Low Visibility, Construction, Emergency Vehicle, and Loss of Control.
- **Circumstances.** Five visually different circumstances per group, each worded in four ways. Changing only a noun or a synonym does not make a new circumstance. The `hazard` bank uses the first two wordings.
- **Pairs.** Every hazardous description has a benign counterpart with the same subject, number, road, weather, and level of detail. Only the condition that makes the subject relevant to the ego vehicle changes, for example a tree across the lane and a tree beyond the guardrail.
- **Wording.** About 5 to 20 words of natural English about what a forward-facing camera can see. Outside General Driving, words such as hazardous, dangerous, safe, or normal are avoided, as are simple negations, repeated phrases, and guesses about intent.
