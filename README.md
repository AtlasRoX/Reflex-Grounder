<p align="center">
  <img src="docs/images/banner.png" alt="Reflex Grounder: find the element a phrase means on any Android screen" width="100%">
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="License: Apache 2.0"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/dependencies-none-brightgreen" alt="No dependencies">
  <img src="https://img.shields.io/badge/model-v0.3-informational" alt="Model v0.3">
</p>

# Reflex Grounder

Reflex Grounder finds the on-screen element a short phrase means: "Save", "the switch next to Bluetooth", "search field", even
"settigns". It works on the Android accessibility tree, runs locally with no LLM and no GPU, and takes about 2 ms per screen.

It is the grounding stage of the phone-control engine in the Eidas Android agent, released on its own so that any Android agent
can use it.

- **Small:** a linear scorer over 27 named features. The model file is under 2 KB of JSON.
- **Calibrated:** it returns a probability, plus a "none of these" option. Below the model's `minConfidence` it abstains, so the agent
  can ask its planner instead of tapping the wrong thing.
- **Safe by design:** some weights have bounds that training cannot cross. These always push down:
  - role mismatches and disabled controls;
  - the opposite action ("Discard" for "save", "Don't allow" for "allow");
  - sentences that only mention the action.
- **Tested against its twin:** this Python package and the Kotlin engine in Eidas compute identical features. The tests check this on
  600 synthetic and 300 real screens.

## Quick start

```bash
pip install git+https://github.com/AtlasRoX/Reflex-Grounder.git
```

```python
from reflex_grounder import Grounder, Query

screen = [
    {"role": "TextView", "name": "Save changes?", "bounds": [80, 400, 920, 470]},
    {"role": "Button", "name": "Discard", "bounds": [500, 520, 700, 580], "clickable": True},
    {"role": "Button", "name": "Save", "bounds": [720, 520, 920, 580], "clickable": True},
]
result = Grounder().ground(Query("save"), screen)
print(result.accepted)     # the Save button, or None when the grounder is not sure
```

## Results

Measured on data never used in training (details in [benchmarks/results.md](benchmarks/results.md)):

<p align="center"><img src="docs/images/results.png" alt="Coverage and precision of three models on synthetic and real screens" width="85%"></p>

| | synthetic coverage | synthetic precision | acted when absent | AndroidControl test top1 | AndroidControl coverage | AndroidControl precision |
|---|---|---|---|---|---|---|
| prior (no training) | 0.662 | 0.9989 | 0 | 0.687 | 0.505 | 0.941 |
| v0.1 | 0.802 | 0.9959 | 0.004 | 0.721 | **0.571** | 0.951 |
| v0.2 | **0.864** | 0.9991 | 0 | **0.730** | 0.557 | 0.959 |
| **v0.3 (bundled)** | 0.857 | **0.9998** | 0 | 0.725 | 0.559 | **0.961** |

- **Synthetic:** 14,999 cases across 31 screen kinds, from apps never used in training, with exact labels.
- **AndroidControl:** the 4,436 test-split click steps whose instruction names the target in words.
  - Precision there is a lower bound: a tap on a card's title counts as wrong when the human tapped the card's picture.
  - On the app_unseen split, v0.3 reaches top1 0.743 and precision 0.971.
- **v0.3 over v0.2:** 16 new screen kinds from real phone tasks (calculator, video search, chat search, new chat, SMS
  thread, dialer, browser, cart, email, notes, timer, camera, app store, calendar event, About device). Two new matching rules: a
  word inside its own negation does not count ("Install" never matches "Uninstall"), and a word inside a squashed name must start
  at a word ("cast" no longer matches "Podcasts"). Synthetic precision rises from 0.9991 to 0.9998; synthetic coverage falls 0.7
  points because the threshold rose from 0.87 to 0.90 to keep real-screen precision at least at v0.2's.
- **v0.2 over v0.1:** a new feature, `missing_word`, stops a shared verb from carrying a different object ("Add Alarm" no
  longer lands on "Add network").
- **Coverage** is the share of cases the grounder acts on correctly. The rest go back to the planner, which is the point: it acts
  only when it is sure.
- **Speed:** 2.5 ms median and 7.6 ms at the 95th percentile per real screen, in pure Python, including indexing the screen.
  Time grows linearly with the number of elements.

The threshold sets the trade-off. Raising it buys precision with coverage:

<p align="center"><img src="docs/images/tradeoff.png" alt="Precision against coverage as the acceptance threshold moves" width="95%"></p>

<p align="center"><img src="docs/images/latency.png" alt="Grounding time per screen against the number of elements" width="85%"></p>

The model card is [model/README.md](model/README.md).

## Install

```bash
pip install git+https://github.com/AtlasRoX/Reflex-Grounder.git            # the grounder: pure Python, no dependencies
pip install "reflex-grounder[train] @ git+https://github.com/AtlasRoX/Reflex-Grounder.git"   # adds numpy, for training
```

From a clone: `pip install .` or `pip install .[train]`.

Python 3.10 or newer.

## Use

```python
from reflex_grounder import Grounder, Query

elements = [  # one dict per accessibility node; bounds are left, top, right, bottom, scaled to 0..999
    {"role": "TextView", "name": "Do you want to save the changes you made?", "bounds": [80, 400, 920, 470], "clickable": False},
    {"role": "Button", "name": "Discard", "bounds": [500, 520, 700, 580], "clickable": True},
    {"role": "Button", "name": "Save", "bounds": [720, 520, 920, 580], "clickable": True},
]

g = Grounder()                       # the bundled model
r = g.ground(Query("save"), elements)
print(r.accepted)                    # the Save button, or None when the grounder is not sure enough
print(r.confidence, r.none)          # its probability, and the probability that the target is not on screen
for c in r.ranked:                   # the top candidates, best first
    print(c.element["name"], round(c.probability, 3))
```

`Query` takes:

- `text`: the words that name the target.
- `role`: optional, e.g. `"switch"` or `"button"`.
- `field=True`: the target is an input.
- `near`: the label the target sits next to, e.g. `Query("", role="switch", near="Bluetooth")`.

### Element fields

| field | meaning |
|---|---|
| `role` | class name, e.g. `Button`, `EditText`, `Switch` |
| `name` | text, content description, or, for an unlabelled tappable node, the text of its children |
| `bounds` | `[left, top, right, bottom]` scaled to 0..999 on both axes |
| `clickable`, `longClickable`, `editable`, `scrollable` | from the node |
| `resourceId` | view id, e.g. `com.app:id/btn_share`; used for icon-only controls |
| `hint`, `placeholder` | the name is a hint, or the field's placeholder |
| `focused`, `secret`, `searchField` | node state |
| `states` | e.g. `["disabled"]` |

Missing fields count as false or empty.

`reflex_grounder.data.a11y` turns an `AndroidAccessibilityForest` proto into this list, the way the Eidas app reads a live screen.

## How it works

<p align="center"><img src="docs/images/how-it-works.png" alt="Pipeline: query and screen, screen index, 27 features, score, act or ask the planner" width="100%"></p>

Each candidate element gets 27 features in [0, 1]:

- **Text match:** exact, prefix, contains, token overlap, trigram similarity for typos.
- **Meaning:** a concept table (`ok`/`okay`/`confirm`, `settings`/`preferences`, ...) with whole-word matching.
  - Negated words name nothing: "Don't allow" never means allow.
  - Opposites conflict: log in vs log out, save vs discard.
- **Resource ids:** for icon-only controls.
- **Role:** match or mismatch, actionable, field fit.
- **Layout:** distance to a `near` label. In lists, a control belongs to the row title above it.
- **Penalties:** disabled, off screen, duplicated, passive text that only talks about the action, and query words the element
  does not carry (`missing_word`). A misspelt, shortened or synonymous word still counts as carried.

The score is `bias + w·x`. A softmax runs over all candidates plus a fixed "none" option with logit 0. A text that only repeats the
name of the tappable row around it is merged into that row, so the two do not split the probability.

Feature names, order and set id (`g1-e222a920`) are in `reflex_grounder/features.py`. A model file names the set it was trained on.

<p align="center"><img src="docs/images/weights.png" alt="Weight of each feature in the released model" width="75%"></p>

## Data

<p align="center"><img src="docs/images/data-pipeline.png" alt="Data pipeline: AndroidControl and synthetic cases to samples, trainer, model and benchmark" width="100%"></p>

Two sources, both turned into training samples by `reflex_grounder.build`:

1. **Synthetic screens** from the Eidas generator: 123,982 training cases in `data/synthetic-train.jsonl.gz` and 14,999 benchmark
   cases in `benchmarks/data/`.
   - 31 kinds of screen (settings, chat, dialog, login, feed, player, calculator, dialer, SMS thread, video search, cart, camera,
     ...) across thousands of made-up app styles.
   - Case kinds: exact, prefix, typo, synonym, role, icon, near-label, field, absent.
   - Labels are exact.
2. **[AndroidControl](https://github.com/google-research/google-research/tree/master/android_control)** (Google Research, Apache 2.0):
   15,283 human demonstrations in 833 real apps.
   - Every click step becomes a case. The query comes from the step instruction ("Click on the Save button" gives `save`);
     `reflex_grounder.data.instructions` does this without a model.
   - The label is the smallest tappable element at the tap point.
   - Positional instructions ("the first result") are skipped.
   - Labels are noisy: a tap on a card's picture is labelled the card, not its title.

The dataset is 50 GB, mostly screenshots. The converter streams it from the public bucket and keeps only the element tables, about
80 MB:

```bash
python -m reflex_grounder.data.androidcontrol --out datasets/androidcontrol --shards 0-19
```

## Train

```bash
python -m reflex_grounder.build --out build/train.jsonl \
    --synthetic data/synthetic-train.jsonl.gz --androidcontrol datasets/androidcontrol --split train
python -m reflex_grounder.trainer build/train.jsonl --out build/grounder.json --target-precision 0.999 \
    --calibrate-exclude androidcontrol --max-absent-accept 0.001 --source-weight androidcontrol=0.5 \
    --source-min-precision androidcontrol=0.9744
```

- Validation holds out whole apps.
- The threshold is the lowest one that reaches the target precision on held-out apps. `--calibrate-exclude androidcontrol` picks
  it on the clean synthetic labels only.
- Safety bounds are on by default (`DEFAULT_BOUNDS` in `trainer.py`).
- `--source-weight androidcontrol=0.5` lowers the pull of the noisy labels.
- `--source-min-precision androidcontrol=0.9744` raises the threshold until precision on held-out real apps reaches that value.
  0.9744 is what v0.2 reached on the same apps, so a release never trades real precision for coverage.
- This exact command reproduces `model/grounder.json`.

Samples recorded on a device by Eidas use the same format and can be added to the list.

## Benchmark

```bash
python -m reflex_grounder.bench --model prior --model bundled --model build/grounder.json \
    --synthetic benchmarks/data/synthetic-bench.jsonl.gz --androidcontrol datasets/androidcontrol --split test
```

- **coverage:** share of cases where the grounder acts on the right element.
- **precision:** share of its actions that are right.
- **absent_act:** share of "absent" cases where it acted anyway. It should stay 0.
- **top1:** the best-ranked element is right, whether or not it was confident enough to act.

On AndroidControl, "right" means the tap lands inside the labelled element.

## Limits

- Only words. It does not read pixels, so an unlabelled icon with no useful resource id cannot be found. Use a vision model for those.
- English concept table. Other languages work for exact and typo matches only.
- It grounds one phrase. Deciding what to do next is the planner's job.

## License

Apache 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Copyright 2026 Ghostcache.

AndroidControl is © Google LLC, Apache 2.0. It is not included here. The test fixture `tests/fixtures/parity-androidcontrol.jsonl.gz`
holds element tables derived from 300 of its screens.
