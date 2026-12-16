"""Computes the data behind the threshold and latency figures and writes benchmarks/curves.json.

    python tools/curves.py --androidcontrol datasets/androidcontrol

For every model and threshold from 0.50 to 0.99: coverage, precision and actions on absent targets, on the synthetic benchmark and on
the AndroidControl test split. For the released model: grounding time per screen against the number of candidates.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from reflex_grounder.data.cases import androidcontrol, inside, synthetic  # noqa: E402
from reflex_grounder.grounder import Grounder, Scorer  # noqa: E402

MODELS = {"prior": None, "synthetic-only": "benchmarks/models/synthetic-only.json", "v0.1": "model/grounder.json"}
THRESHOLDS = [round(0.50 + 0.01 * i, 2) for i in range(50)]


def outcomes(g: Grounder, cases: list[dict], real: bool) -> list[tuple[float, bool, bool]]:
    """(confidence, best is right, target absent) per case."""
    out = []
    for c in cases:
        r = g.ground(c["query"], c["elements"])
        t = c["elements"][c["target"]] if c["target"] is not None else None
        b = r.best.element if r.best else None
        right = b is not None and t is not None and (b is t or (real and inside(b, t)))
        out.append((r.confidence, right, t is None))
    return out


def sweep(rows: list[tuple[float, bool, bool]]) -> list[dict]:
    with_target = sum(1 for r in rows if not r[2])
    absent = len(rows) - with_target
    pts = []
    for th in THRESHOLDS:
        acted = [r for r in rows if r[0] >= th]
        right = sum(1 for r in acted if r[1])
        pts.append({"threshold": th, "coverage": round(right / with_target, 4), "precision": round(right / len(acted), 4) if acted else None,
                    "absent_act": round(sum(1 for r in acted if r[2]) / absent, 5) if absent else None})
    return pts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", default="benchmarks/data/synthetic-bench.jsonl.gz")
    ap.add_argument("--androidcontrol", required=True)
    ap.add_argument("--out", default="benchmarks/curves.json")
    a = ap.parse_args()
    syn = list(synthetic(a.synthetic))
    real = list(androidcontrol(a.androidcontrol, "test"))
    result: dict = {"thresholds": {}, "latency": []}
    for name, path in MODELS.items():
        g = Grounder(Scorer.prior() if path is None else Scorer.load(path))
        result["thresholds"][name] = {"shipped": g.threshold, "synthetic": sweep(outcomes(g, syn, False)),
                                      "androidcontrol": sweep(outcomes(g, real, True))}
        print(name, "done", file=sys.stderr)
    g = Grounder(Scorer.load(MODELS["v0.1"]))
    for c in real:
        best = float("inf")
        for _ in range(3):  # best of three: the cost of grounding, not of the machine's other work
            t0 = time.perf_counter()
            g._cached = None
            g.ground(c["query"], c["elements"])
            best = min(best, (time.perf_counter() - t0) * 1000)
        result["latency"].append([len(g.index(c["elements"]).candidates), round(best, 4)])
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, separators=(",", ":"))
        f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
