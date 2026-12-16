# Benchmark results

Run on 2026-12-16 with:

```bash
python -m reflex_grounder.bench --model prior --model <synthetic-only model> --model model/grounder.json \
    --synthetic benchmarks/data/synthetic-bench.jsonl.gz --androidcontrol datasets/androidcontrol --split test --json benchmarks/results.json
```

Models:

- **prior:** hand-set weights, no training. The fallback when no model file loads.
- **synthetic-only:** trained on 67,099 synthetic samples. Shipped in Eidas before this release.
- **v0.1 (released):** trained on 56,087 synthetic and 30,170 AndroidControl train samples (12,756 apps). AndroidControl samples
  have loss weight 0.3 because their labels are noisy. Threshold 0.83, picked on held-out apps.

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
| prior | all | 15000 | 0.9182 | 0.6380 | 0.9990 | 0.0000 |
| prior | exact | 2723 | 1.0000 | 1.0000 | 1.0000 | - |
| prior | field | 957 | 1.0000 | 1.0000 | 1.0000 | - |
| prior | icon | 672 | 0.7083 | 0.6354 | 1.0000 | - |
| prior | near | 483 | 0.9814 | 0.9296 | 1.0000 | - |
| prior | prefix | 2509 | 0.9438 | 0.5002 | 1.0000 | - |
| prior | role | 338 | 1.0000 | 0.2160 | 1.0000 | - |
| prior | synonym | 1985 | 0.7647 | 0.7270 | 1.0000 | - |
| prior | typo | 2632 | 0.9267 | 0.1976 | 0.9848 | - |
| synthetic-only | absent | 2701 | - | - | - | 0.0000 |
| synthetic-only | all | 15000 | 0.9380 | 0.8309 | 0.9990 | 0.0000 |
| synthetic-only | exact | 2723 | 1.0000 | 0.9930 | 1.0000 | - |
| synthetic-only | field | 957 | 1.0000 | 1.0000 | 1.0000 | - |
| synthetic-only | icon | 672 | 0.6324 | 0.4405 | 0.9933 | - |
| synthetic-only | near | 483 | 0.9793 | 0.9586 | 1.0000 | - |
| synthetic-only | prefix | 2509 | 0.9988 | 0.9912 | 1.0000 | - |
| synthetic-only | role | 338 | 1.0000 | 0.8166 | 1.0000 | - |
| synthetic-only | synonym | 1985 | 0.7673 | 0.7234 | 1.0000 | - |
| synthetic-only | typo | 2632 | 0.9848 | 0.6079 | 0.9950 | - |
| v0.1 (released) | absent | 2701 | - | - | - | 0.0000 |
| v0.1 (released) | all | 15000 | 0.9379 | 0.7956 | 0.9990 | 0.0000 |
| v0.1 (released) | exact | 2723 | 1.0000 | 0.9820 | 1.0000 | - |
| v0.1 (released) | field | 957 | 1.0000 | 1.0000 | 1.0000 | - |
| v0.1 (released) | icon | 672 | 0.6384 | 0.4405 | 0.9933 | - |
| v0.1 (released) | near | 483 | 0.9793 | 0.9524 | 1.0000 | - |
| v0.1 (released) | prefix | 2509 | 0.9988 | 0.9900 | 1.0000 | - |
| v0.1 (released) | role | 338 | 1.0000 | 0.2189 | 1.0000 | - |
| v0.1 (released) | synonym | 1985 | 0.7673 | 0.6962 | 1.0000 | - |
| v0.1 (released) | typo | 2632 | 0.9825 | 0.5540 | 0.9945 | - |

### androidcontrol test

| model | slice | n | top1 | coverage | precision | absent_act |
|---|---|---|---|---|---|---|
| prior | all | 4436 | 0.7085 | 0.4964 | 0.9410 | - |
| prior | test:IDD | 2179 | 0.7109 | 0.4883 | 0.9399 | - |
| prior | test:app_unseen | 1752 | 0.7169 | 0.5120 | 0.9604 | - |
| prior | test:category_unseen | 1952 | 0.7054 | 0.5020 | 0.9608 | - |
| prior | test:task_unseen | 2226 | 0.7066 | 0.5072 | 0.9416 | - |
| synthetic-only | all | 4436 | 0.7096 | 0.5624 | 0.9462 | - |
| synthetic-only | test:IDD | 2179 | 0.7035 | 0.5544 | 0.9372 | - |
| synthetic-only | test:app_unseen | 1752 | 0.7237 | 0.5788 | 0.9539 | - |
| synthetic-only | test:category_unseen | 1952 | 0.7157 | 0.5686 | 0.9561 | - |
| synthetic-only | test:task_unseen | 2226 | 0.7165 | 0.5719 | 0.9550 | - |
| v0.1 (released) | all | 4436 | 0.7205 | 0.5708 | 0.9508 | - |
| v0.1 (released) | test:IDD | 2179 | 0.7136 | 0.5645 | 0.9418 | - |
| v0.1 (released) | test:app_unseen | 1752 | 0.7334 | 0.5833 | 0.9569 | - |
| v0.1 (released) | test:category_unseen | 1952 | 0.7249 | 0.5743 | 0.9589 | - |
| v0.1 (released) | test:task_unseen | 2226 | 0.7282 | 0.5786 | 0.9598 | - |

Latency, Python 3.13 on a desktop CPU, per screen including indexing:

- prior: threshold 0.8, Python grounding latency per screen {'median': 0.794, 'p95': 3.311}
- bundled: threshold 0.8, Python grounding latency per screen {'median': 0.809, 'p95': 3.264}
- v0.1 (released): threshold 0.83, Python grounding latency per screen {'median': 0.759, 'p95': 3.242}

The Kotlin engine in Eidas computes the same features and runs faster.

## Notes

- The **role** slice drops for v0.1: 0.82 → 0.22. Those cases ask for a switch next to a row title that is itself tappable.
  - Both models score the switch first (top1 1.0), at about 0.79–0.81 confidence. The old model's 0.80 threshold happened to fall
    just under them.
  - At v0.1's threshold these steps go to the planner instead.
- No model acted on any synthetic case whose target was absent.
