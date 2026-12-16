# Model card: reflex-grounder v0.1

`grounder.json` is the released model. The same file ships inside the package as `reflex_grounder/grounder.json` and in Eidas.

| | |
|---|---|
| Type | linear scorer, softmax over candidates plus a fixed "none" option |
| Features | 26, set `g1-39f797af` (`reflex_grounder/features.py`) |
| Size | under 2 KB of JSON |
| Threshold (`minConfidence`) | 0.83 |
| Training data | 56,087 synthetic samples and 30,170 AndroidControl train-split samples, from 12,756 apps |
| Loss weight | AndroidControl 0.3 (noisy labels), synthetic 1.0 |
| Safety bounds | the trainer defaults (`DEFAULT_BOUNDS`) |
| License | Apache 2.0 |

`training-report.json` is the trainer's output. It covers the validation apps held out from training, broken down by source.

## Results on data never used in training

| | synthetic coverage | synthetic precision | acted when absent | AndroidControl test top1 | AndroidControl coverage | AndroidControl precision |
|---|---|---|---|---|---|---|
| prior (no training) | 0.638 | 0.999 | 0 | 0.709 | 0.496 | 0.941 |
| synthetic-only | 0.831 | 0.999 | 0 | 0.710 | 0.562 | 0.946 |
| **v0.1** | 0.796 | 0.999 | 0 | **0.721** | **0.571** | **0.951** |

On the AndroidControl app_unseen split, v0.1 reaches top1 0.733, coverage 0.583 and precision 0.957. Full tables are in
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
