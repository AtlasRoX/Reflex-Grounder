# Benchmark results

Run on 2026-12-16 with:

```bash
python -m reflex_grounder.bench --model prior --model benchmarks/models/v0.1.json --model model/grounder.json \
    --synthetic benchmarks/data/synthetic-bench.jsonl.gz --androidcontrol datasets/androidcontrol --split test --json benchmarks/results.json
```

Models:

- **prior:** hand-set weights, no training. The fallback when no model file loads.
- **v0.1:** the first release, kept in `benchmarks/models/v0.1.json`. Trained without the `missing_word` feature, which it weighs 0.
- **v0.2 (released):** adds `missing_word`, the share of the query's words the element lacks. Trained on 56,087 synthetic and 30,170
  AndroidControl train samples (12,756 apps). AndroidControl samples have loss weight 0.3 because their labels are noisy.
  Threshold 0.87, picked on held-out apps.

Data:

- **Synthetic:** 15,000 cases from 3,000 screens of apps never used in training (seed 99). Labels are exact.
- **AndroidControl:** every click step in the test split whose instruction names its target in words; 4,436 steps. Steps can be in
  more than one subsplit.
  - **Never used in training.**
  - A step counts as right when the tapped element's centre lies inside the element at the human's tap point.
  - These labels are noisy, so the precision here is a lower bound. Many counted errors are taps on a card's title when the human
    tapped the card's picture.

<p align="center"><img src="../docs/images/kinds.png" alt="Synthetic coverage by kind of query" width="85%"></p>

### synthetic (unseen apps)

| model | slice | n | top1 | coverage | precision | absent_act |
|---|---|---|---|---|---|---|
| prior | absent | 2701 | - | - | - | 0.0000 |
| prior | all | 15000 | 0.9138 | 0.6461 | 1.0000 | 0.0000 |
| prior | exact | 2723 | 1.0000 | 1.0000 | 1.0000 | - |
| prior | field | 957 | 1.0000 | 1.0000 | 1.0000 | - |
| prior | icon | 672 | 0.7753 | 0.6354 | 1.0000 | - |
| prior | near | 483 | 0.9876 | 0.9296 | 1.0000 | - |
| prior | prefix | 2509 | 0.9438 | 0.5688 | 1.0000 | - |
| prior | role | 338 | 1.0000 | 0.2219 | 1.0000 | - |
| prior | synonym | 1985 | 0.7365 | 0.7275 | 1.0000 | - |
| prior | typo | 2632 | 0.9092 | 0.1687 | 1.0000 | - |
| v0.1 | absent | 2701 | - | - | - | 0.0000 |
| v0.1 | all | 15000 | 0.9379 | 0.7956 | 0.9990 | 0.0000 |
| v0.1 | exact | 2723 | 1.0000 | 0.9820 | 1.0000 | - |
| v0.1 | field | 957 | 1.0000 | 1.0000 | 1.0000 | - |
| v0.1 | icon | 672 | 0.6384 | 0.4405 | 0.9933 | - |
| v0.1 | near | 483 | 0.9793 | 0.9524 | 1.0000 | - |
| v0.1 | prefix | 2509 | 0.9988 | 0.9900 | 1.0000 | - |
| v0.1 | role | 338 | 1.0000 | 0.2189 | 1.0000 | - |
| v0.1 | synonym | 1985 | 0.7673 | 0.6962 | 1.0000 | - |
| v0.1 | typo | 2632 | 0.9825 | 0.5540 | 0.9945 | - |
| v0.2 (released) | absent | 2701 | - | - | - | 0.0000 |
| v0.2 (released) | all | 15000 | 0.9433 | 0.8523 | 0.9998 | 0.0000 |
| v0.2 (released) | exact | 2723 | 1.0000 | 0.9813 | 1.0000 | - |
| v0.2 (released) | field | 957 | 1.0000 | 0.9561 | 1.0000 | - |
| v0.2 (released) | icon | 672 | 0.7619 | 0.4211 | 0.9930 | - |
| v0.2 (released) | near | 483 | 0.9876 | 0.9482 | 1.0000 | - |
| v0.2 (released) | prefix | 2509 | 0.9988 | 0.9884 | 1.0000 | - |
| v0.2 (released) | role | 338 | 1.0000 | 0.2189 | 1.0000 | - |
| v0.2 (released) | synonym | 1985 | 0.7365 | 0.7199 | 1.0000 | - |
| v0.2 (released) | typo | 2632 | 0.9981 | 0.8248 | 1.0000 | - |

### androidcontrol test

| model | slice | n | top1 | coverage | precision | absent_act |
|---|---|---|---|---|---|---|
| prior | all | 4436 | 0.6869 | 0.5052 | 0.9400 | - |
| prior | androidcontrol | 4436 | 0.6869 | 0.5052 | 0.9400 | - |
| prior | test:IDD | 2179 | 0.6833 | 0.4998 | 0.9404 | - |
| prior | test:app_unseen | 1752 | 0.7055 | 0.5177 | 0.9578 | - |
| prior | test:category_unseen | 1952 | 0.6890 | 0.5077 | 0.9584 | - |
| prior | test:task_unseen | 2226 | 0.6905 | 0.5135 | 0.9392 | - |
| v0.1 | all | 4436 | 0.7205 | 0.5708 | 0.9508 | - |
| v0.1 | androidcontrol | 4436 | 0.7205 | 0.5708 | 0.9508 | - |
| v0.1 | test:IDD | 2179 | 0.7136 | 0.5645 | 0.9418 | - |
| v0.1 | test:app_unseen | 1752 | 0.7334 | 0.5833 | 0.9569 | - |
| v0.1 | test:category_unseen | 1952 | 0.7249 | 0.5743 | 0.9589 | - |
| v0.1 | test:task_unseen | 2226 | 0.7282 | 0.5786 | 0.9598 | - |
| v0.2 (released) | all | 4436 | 0.7304 | 0.5564 | 0.9588 | - |
| v0.2 (released) | androidcontrol | 4436 | 0.7304 | 0.5564 | 0.9588 | - |
| v0.2 (released) | test:IDD | 2179 | 0.7168 | 0.5539 | 0.9459 | - |
| v0.2 (released) | test:app_unseen | 1752 | 0.7574 | 0.5702 | 0.9737 | - |
| v0.2 (released) | test:category_unseen | 1952 | 0.7439 | 0.5584 | 0.9723 | - |
| v0.2 (released) | test:task_unseen | 2226 | 0.7439 | 0.5606 | 0.9720 | - |

Latency, Python 3.13 on a desktop CPU, per screen including indexing:

- prior: threshold 0.8, median 0.876 ms, p95 3.73 ms
- v0.1: threshold 0.83, median 0.87 ms, p95 3.676 ms
- v0.2 (released): threshold 0.87, median 0.884 ms, p95 3.701 ms

The Kotlin engine in Eidas computes the same features. On a OnePlus CPH2605 (MediaTek MT6833, 3.7 GB RAM) one grounding takes a
median of 3.9 ms on synthetic screens and 8.2 ms on the phone's own screens.

## Notes

- **Why v0.2.** On a real phone, v0.1 tapped "Add network" when asked for "Add Alarm" (p 0.99): the shared verb outweighed the
  different object. `missing_word` counts the query's words the element does not carry. A word still counts as carried when it
  is misspelt by one slip, cut short, or part of a synonym the element shares. Its weight is held at -10 or below.
- **Typos** gain the most: synthetic coverage 0.55 → 0.82, because a near-miss name no longer looks like a different control.
- **Real screens:** precision rises from 0.951 to 0.959 (0.957 → 0.974 on apps never seen in training), and coverage falls 1.5
  points. The extra abstentions go to the planner.
- **Role** cases (a switch next to a row title that is itself tappable) stay at about 0.22 coverage. The switch ranks first
  (top1 1.0) but below the threshold, so these steps go to the planner.
- No model acted on any synthetic case whose target was absent.
