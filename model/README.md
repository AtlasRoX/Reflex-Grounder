# Model card: reflex-grounder v0.3

`grounder.json` is the released model. The same file ships inside the package as `reflex_grounder/grounder.json` and in Eidas.

| | |
|---|---|
| Type | linear scorer, softmax over candidates plus a fixed "none" option |
| Features | 27, set `g1-e222a920` (`reflex_grounder/features.py`) |
| Size | under 2 KB of JSON |
| Threshold (`minConfidence`) | 0.90 |
| Training data | 117,182 synthetic samples from 31 screen kinds and 30,176 AndroidControl train-split samples, from 25,554 apps |
| Loss weight | AndroidControl 0.5 (noisy labels), synthetic 1.0 |
| Safety bounds | the trainer defaults (`DEFAULT_BOUNDS`): `missing_word` at most -10, `field_miss` at most -8, `extra_concept` at most -3 |
| License | Apache 2.0 |

`training-report.json` is the trainer's output. It covers the validation apps held out from training, broken down by source.

## Results on data never used in training

| | synthetic coverage | synthetic precision | acted when absent | AndroidControl test top1 | AndroidControl coverage | AndroidControl precision |
|---|---|---|---|---|---|---|
| prior (no training) | 0.662 | 0.9989 | 0 | 0.687 | 0.505 | 0.941 |
| v0.1 | 0.802 | 0.9959 | 0.004 | 0.721 | **0.571** | 0.951 |
| v0.2 | **0.864** | 0.9991 | 0 | **0.730** | 0.557 | 0.959 |
| **v0.3** | 0.857 | **0.9998** | 0 | 0.725 | 0.559 | **0.961** |

Synthetic: 14,999 cases across 31 screen kinds. AndroidControl: 4,436 test-split steps. On the AndroidControl app_unseen split,
v0.3 reaches top1 0.743, coverage 0.568 and precision 0.971. Full tables are in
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

## Changes from v0.2

- **Why:** whole tasks on a real phone (calculate, search a video, message someone, open About phone) met screens the 15 screen
  kinds of v0.2 did not cover. v0.2 refused "About phone" where the phone says "About device" (0.25), and refused to type into an
  SMS box labelled with the carrier's name (0.86). v0.3 does both (0.9997 and 0.997).
- **16 new screen kinds** in the synthetic data: calculator, video home, video search, chat search, new chat, SMS thread, dialer,
  browser, cart, email compose, note editor, timer, camera, app store, event editor and About device.
- **New concepts:** About device, compose / new chat, equals, multiply, divide, and camera capture. "About phone" and "About
  device" now match, and so do "times" and "Multiply".
- **Two matching rules** (same features, same set id):
  - A word inside its own negation is not that word: "Install" does not match "Uninstall", "connect" does not match
    "Disconnect".
  - A word found inside a squashed name must start at a word: "cast" no longer matches "Podcasts".
- **Two new safety bounds:** `field_miss` at most -8, so typing never lands on a button that names the field ("Send message" for
  the message box), and `extra_concept` at most -3, so "cart" does not tap "Add to cart".
- **Threshold rule:** 0.90 is the lowest threshold where real precision on held-out apps reaches v0.2's on the same apps
  (0.9744), set with `--source-min-precision androidcontrol=0.9744`.
- **Effect:** synthetic precision 0.9991 to 0.9998 (2 wrong actions instead of 10), real precision 0.959 to 0.961. Synthetic
  coverage falls 0.7 points because of the higher threshold.
- v0.2 is kept in `benchmarks/models/v0.2.json`.

## Changes from v0.1

- **New feature `missing_word`:** the share of the query's words the element does not carry. A word still counts as carried when
  it is misspelt by one slip, cut short, part of the element's resource id, or part of a synonym the element shares.
- **Why:** on a real phone, v0.1 tapped "Add network" when asked for "Add Alarm" (p 0.99). The shared verb outweighed the
  different object. v0.2 scores that case at 0.79, below its threshold, and hands it to the planner.
- **Effect:** synthetic typo coverage rises from 0.55 to 0.82, and real precision on unseen apps from 0.957 to 0.974. Real
  coverage falls 1.5 points.
- v0.1 is kept in `benchmarks/models/v0.1.json`.
