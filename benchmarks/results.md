# Benchmark results

Run on 2026-12-16 with:

```bash
python -m reflex_grounder.bench --model prior --model benchmarks/models/v0.1.json --model benchmarks/models/v0.2.json \
    --model model/grounder.json --synthetic benchmarks/data/synthetic-bench.jsonl.gz --androidcontrol datasets/androidcontrol \
    --split test --json benchmarks/results.json
```

Models:

- **prior:** hand-set weights, no training. The fallback when no model file loads.
- **v0.1:** the first release, kept in `benchmarks/models/v0.1.json`. Trained without the `missing_word` feature, which it weighs 0.
- **v0.2:** adds `missing_word`, the share of the query's words the element lacks. Kept in `benchmarks/models/v0.2.json`.
- **v0.3 (released):** trained on 31 kinds of synthetic screen (16 new ones from tasks run on a real phone) and the same
  AndroidControl train steps; 147,357 samples from 25,554 apps. AndroidControl samples have loss weight 0.5 because their labels
  are noisy. Threshold 0.90, picked on held-out apps (see the model card).

Every model is scored with the current features, so the table compares weights, not feature code. Two feature rules changed in
v0.3 and also help the older models: a word inside its own negation ("install" in "Uninstall") is not carried, and a word found
in a name with its spaces dropped must start where a word starts ("cast" is not in "Podcasts").

Data:

- **Synthetic:** 14,999 cases from 3,000 screens of apps never used in training (seed 99), covering all 31 kinds of screen. Labels
  are exact. This set replaces the 15-kind one used for v0.2, so its numbers are not comparable with the v0.2 release notes.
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
| prior | absent | 2727 | - | - | - | 0.0000 |
| prior | all | 14999 | 0.9367 | 0.6617 | 0.9989 | 0.0000 |
| prior | exact | 2630 | 1.0000 | 1.0000 | 1.0000 | - |
| prior | field | 1136 | 1.0000 | 0.8952 | 1.0000 | - |
| prior | icon | 845 | 0.8639 | 0.6840 | 1.0000 | - |
| prior | near | 486 | 0.9897 | 0.9115 | 1.0000 | - |
| prior | prefix | 2466 | 0.9262 | 0.5288 | 0.9947 | - |
| prior | role | 260 | 1.0000 | 0.5115 | 1.0000 | - |
| prior | synonym | 1796 | 0.8497 | 0.8480 | 1.0000 | - |
| prior | typo | 2653 | 0.9227 | 0.1855 | 0.9960 | - |
| v0.1 | absent | 2727 | - | - | 0.0000 | 0.0040 |
| v0.1 | all | 14999 | 0.9403 | 0.8021 | 0.9959 | 0.0040 |
| v0.1 | exact | 2630 | 0.9954 | 0.9829 | 1.0000 | - |
| v0.1 | field | 1136 | 0.9076 | 0.8380 | 0.9754 | - |
| v0.1 | icon | 845 | 0.7018 | 0.4852 | 1.0000 | - |
| v0.1 | near | 486 | 0.9630 | 0.8354 | 1.0000 | - |
| v0.1 | prefix | 2466 | 0.9980 | 0.9801 | 0.9992 | - |
| v0.1 | role | 260 | 1.0000 | 0.5115 | 1.0000 | - |
| v0.1 | synonym | 1796 | 0.8530 | 0.8224 | 1.0000 | - |
| v0.1 | typo | 2653 | 0.9710 | 0.5515 | 0.9973 | - |
| v0.2 | absent | 2727 | - | - | - | 0.0000 |
| v0.2 | all | 14999 | 0.9592 | 0.8643 | 0.9991 | 0.0000 |
| v0.2 | exact | 2630 | 1.0000 | 0.9856 | 1.0000 | - |
| v0.2 | field | 1136 | 0.9173 | 0.8046 | 0.9924 | - |
| v0.2 | icon | 845 | 0.8675 | 0.4793 | 1.0000 | - |
| v0.2 | near | 486 | 0.9897 | 0.9095 | 1.0000 | - |
| v0.2 | prefix | 2466 | 0.9968 | 0.9765 | 0.9988 | - |
| v0.2 | role | 260 | 1.0000 | 0.5115 | 1.0000 | - |
| v0.2 | synonym | 1796 | 0.8497 | 0.8424 | 1.0000 | - |
| v0.2 | typo | 2653 | 0.9955 | 0.8292 | 1.0000 | - |
| v0.3 (released) | absent | 2727 | - | - | - | 0.0000 |
| v0.3 (released) | all | 14999 | 0.9641 | 0.8571 | 0.9998 | 0.0000 |
| v0.3 (released) | exact | 2630 | 1.0000 | 0.9844 | 1.0000 | - |
| v0.3 (released) | field | 1136 | 1.0000 | 0.8345 | 1.0000 | - |
| v0.3 (released) | icon | 845 | 0.8521 | 0.4485 | 1.0000 | - |
| v0.3 (released) | near | 486 | 0.9877 | 0.8868 | 1.0000 | - |
| v0.3 (released) | prefix | 2466 | 0.9976 | 0.9870 | 0.9992 | - |
| v0.3 (released) | role | 260 | 1.0000 | 0.3269 | 1.0000 | - |
| v0.3 (released) | synonym | 1796 | 0.8497 | 0.8424 | 1.0000 | - |
| v0.3 (released) | typo | 2653 | 0.9872 | 0.8063 | 1.0000 | - |

### androidcontrol test

| model | slice | n | top1 | coverage | precision | absent_act |
|---|---|---|---|---|---|---|
| prior | all | 4436 | 0.6867 | 0.5054 | 0.9408 | - |
| prior | androidcontrol | 4436 | 0.6867 | 0.5054 | 0.9408 | - |
| prior | test:IDD | 2179 | 0.6833 | 0.5002 | 0.9421 | - |
| prior | test:app_unseen | 1752 | 0.7049 | 0.5177 | 0.9578 | - |
| prior | test:category_unseen | 1952 | 0.6885 | 0.5077 | 0.9584 | - |
| prior | test:task_unseen | 2226 | 0.6900 | 0.5135 | 0.9392 | - |
| v0.1 | all | 4436 | 0.7205 | 0.5710 | 0.9508 | - |
| v0.1 | androidcontrol | 4436 | 0.7205 | 0.5710 | 0.9508 | - |
| v0.1 | test:IDD | 2179 | 0.7136 | 0.5649 | 0.9419 | - |
| v0.1 | test:app_unseen | 1752 | 0.7334 | 0.5833 | 0.9569 | - |
| v0.1 | test:category_unseen | 1952 | 0.7249 | 0.5743 | 0.9589 | - |
| v0.1 | test:task_unseen | 2226 | 0.7282 | 0.5786 | 0.9598 | - |
| v0.2 | all | 4436 | 0.7304 | 0.5568 | 0.9589 | - |
| v0.2 | androidcontrol | 4436 | 0.7304 | 0.5568 | 0.9589 | - |
| v0.2 | test:IDD | 2179 | 0.7168 | 0.5544 | 0.9460 | - |
| v0.2 | test:app_unseen | 1752 | 0.7568 | 0.5702 | 0.9737 | - |
| v0.2 | test:category_unseen | 1952 | 0.7433 | 0.5589 | 0.9724 | - |
| v0.2 | test:task_unseen | 2226 | 0.7439 | 0.5611 | 0.9720 | - |
| v0.3 (released) | all | 4436 | 0.7252 | 0.5586 | 0.9612 | - |
| v0.3 (released) | androidcontrol | 4436 | 0.7252 | 0.5586 | 0.9612 | - |
| v0.3 (released) | test:IDD | 2179 | 0.7136 | 0.5576 | 0.9514 | - |
| v0.3 (released) | test:app_unseen | 1752 | 0.7432 | 0.5679 | 0.9707 | - |
| v0.3 (released) | test:category_unseen | 1952 | 0.7341 | 0.5579 | 0.9715 | - |
| v0.3 (released) | test:task_unseen | 2226 | 0.7372 | 0.5615 | 0.9713 | - |

Latency, Python 3.13 on a desktop CPU, per screen including indexing:

- prior: threshold 0.8, median 1.197 ms, p95 4.807 ms
- v0.1: threshold 0.83, median 1.158 ms, p95 4.93 ms
- v0.2: threshold 0.87, median 1.265 ms, p95 5.101 ms
- v0.3 (released): threshold 0.9, median 1.188 ms, p95 4.675 ms

The Kotlin engine in Eidas computes the same features. On a OnePlus CPH2605 (MediaTek MT6833, 3.7 GB RAM) one grounding with v0.3
takes a median of 5.5 ms on synthetic screens and 7.6 ms on the phone's own screens.

## Notes

- **Why v0.3.** Tasks run on a real phone (search a video, message someone, calculate, open About phone) met screens the 15 kinds
  did not cover. v0.2 refused "About phone" where the phone says "About device" (0.25), and refused to type into an SMS box
  labelled with the carrier's name (0.86). v0.3 does both (0.9997 and 0.997).
- **Fewer wrong actions.** Synthetic precision rises from 0.9991 to 0.9998: 2 wrong actions instead of 10, on 12,272 cases with a target. Typing
  into a button that names the field ("Send message" for the message box) is gone: its weight is now held at -8 or below.
  Tapping "Add to cart" when the cart icon is asked is gone too: an extra action the query does not name is held at -3 or below.
- **Real screens:** precision 0.959 → 0.961 and coverage 0.557 → 0.559. On apps never seen in training: precision 0.971.
- **Coverage** on the synthetic set falls 0.7 points (0.864 → 0.857). The threshold is 0.90 instead of 0.87, because real-screen
  precision on held-out apps must not fall below v0.2's.
- **v0.1** acts on 0.4% of synthetic screens without the target: it taps "Uninstall" when "Install" is asked. It does not weigh
  `missing_word`.
- **Role** cases (a switch next to a row title that is itself tappable) stay low. The switch ranks first (top1 1.0) but below
  the threshold, so these steps go to the planner.
