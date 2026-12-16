# Model card: reflex-grounder v0.2

`grounder.json` is the released model. The same file ships inside the package as `reflex_grounder/grounder.json` and in Eidas.

| | |
|---|---|
| Type | linear scorer, softmax over candidates plus a fixed "none" option |
| Features | 27, set `g1-e222a920` (`reflex_grounder/features.py`) |
| Size | under 2 KB of JSON |
| Threshold (`minConfidence`) | 0.87 |
| Training data | 56,087 synthetic samples and 30,170 AndroidControl train-split samples, from 12,756 apps |
| Loss weight | AndroidControl 0.3 (noisy labels), synthetic 1.0 |
| Safety bounds | the trainer defaults (`DEFAULT_BOUNDS`); `missing_word` at most -10 |
| License | Apache 2.0 |

`training-report.json` is the trainer's output. It covers the validation apps held out from training, broken down by source.

## Results on data never used in training

| | synthetic coverage | synthetic precision | acted when absent | AndroidControl test top1 | AndroidControl coverage | AndroidControl precision |
|---|---|---|---|---|---|---|
| prior (no training) | 0.646 | 1.000 | 0 | 0.687 | 0.505 | 0.940 |
| v0.1 | 0.796 | 0.999 | 0 | 0.721 | **0.571** | 0.951 |
| **v0.2** | **0.852** | **0.9998** | 0 | **0.730** | 0.556 | **0.959** |

On the AndroidControl app_unseen split, v0.2 reaches top1 0.757, coverage 0.570 and precision 0.974. Full tables are in
[../benchmarks/results.md](../benchmarks/results.md).

AndroidControl precision is a lower bound: a step counts as wrong when the tap lands outside the element the human tapped, even
when it lands on the same card.

## Intended use

- Ground a short phrase from a planner ("Save", "search field", "switch next to Wi-Fi") to an element of an Android accessibility
  tree before tapping or typing.
- Escalate to the planner whenever `accepted` is None.

## Not for

- Finding icons that have no text and no meaningful resource id. Use vision for those.
- Deciding which action to take.
- Text in languages other than English, beyond exact and typo matches.

## Known limits

- **A switch beside a tappable row title.** The model ranks the switch first, but at about 0.79 confidence, below the threshold, so
  the step goes to the planner.
- **The same name twice.** Two "Delete" buttons in different rows get split probability. Pass `near` to tell them apart.

## Changes from v0.1

- **New feature `missing_word`:** the share of the query's words the element does not carry. A word still counts as carried when
  it is misspelt by one slip, cut short, part of the element's resource id, or part of a synonym the element shares.
- **Why:** on a real phone, v0.1 tapped "Add network" when asked for "Add Alarm" (p 0.99). The shared verb outweighed the
  different object. v0.2 scores that case at 0.79, below its threshold, and hands it to the planner.
- **Effect:** synthetic typo coverage rises from 0.55 to 0.82, and real precision on unseen apps from 0.957 to 0.974. Real
  coverage falls 1.5 points.
- v0.1 is kept in `benchmarks/models/v0.1.json`.
