"""Benchmarks grounding models on synthetic cases and on real AndroidControl screens.

    python -m reflex_grounder.bench --model prior --model bundled \\
        --synthetic benchmarks/data/synthetic-bench.jsonl.gz --androidcontrol datasets/androidcontrol --json benchmarks/results.json

Per group it reports:
- top1: the best-scored element is right (whether or not the model would act);
- coverage: the model acts, and acts right, as a share of cases whose target is on screen;
- precision: share of the model's actions that are right;
- absent_act: share of cases without the target on screen where the model still acts (a wrong action).
Right means the chosen element is the target (synthetic), or tapping its centre lands inside the target (AndroidControl, as in its
own evaluation).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict

from .data.cases import androidcontrol, inside, synthetic
from .grounder import Grounder, Scorer


class Tally:
    def __init__(self) -> None:
        self.n = self.with_target = self.top1 = self.acted = self.acted_right = self.absent = self.absent_acted = 0

    def add(self, has_target: bool, best_right: bool, acted: bool, acted_right: bool) -> None:
        self.n += 1
        if has_target:
            self.with_target += 1
            self.top1 += best_right
        else:
            self.absent += 1
            self.absent_acted += acted
        self.acted += acted
        self.acted_right += acted_right

    def row(self) -> dict:
        r = lambda a, b: round(a / b, 4) if b else None
        return {"n": self.n, "top1": r(self.top1, self.with_target), "coverage": r(self.acted_right, self.with_target),
                "precision": r(self.acted_right, self.acted), "absent_act": r(self.absent_acted, self.absent)}


def scorer_of(name: str) -> Scorer:
    return Scorer.prior() if name == "prior" else Scorer.bundled() if name == "bundled" else Scorer.load(name)


def run(model: str, groups: dict[str, list[dict]]) -> dict:
    g = Grounder(scorer_of(model))
    out: dict = {"threshold": g.threshold, "groups": {}}
    times: list[float] = []
    for group, cases in groups.items():
        tallies: dict[str, Tally] = defaultdict(Tally)
        for c in cases:
            t0 = time.perf_counter()
            r = g.ground(c["query"], c["elements"])
            times.append((time.perf_counter() - t0) * 1000)
            target = c["elements"][c["target"]] if c["target"] is not None else None
            if target is None:
                right = lambda e: False
            elif c["kind"] == "androidcontrol":
                right = lambda e, t=target: e is t or inside(e, t)
            else:
                right = lambda e, t=target: e is t
            best = r.best.element if r.best else None
            acted = r.accepted
            keys = ["all", c["kind"]] + [f"test:{s}" for s in c.get("subsplits", [])]
            for k in dict.fromkeys(keys):
                tallies[k].add(target is not None, best is not None and right(best), acted is not None, acted is not None and right(acted))
        out["groups"][group] = {k: t.row() for k, t in sorted(tallies.items())}
    times.sort()
    out["latency_ms"] = {"median": round(statistics.median(times), 3), "p95": round(times[int(0.95 * (len(times) - 1))], 3)} if times else {}
    return out


def table(results: dict) -> str:
    lines = []
    for group in next(iter(results.values()))["groups"]:
        lines += [f"\n### {group}\n", "| model | slice | n | top1 | coverage | precision | absent_act |", "|---|---|---|---|---|---|---|"]
        for model, res in results.items():
            for k, row in res["groups"][group].items():
                fmt = lambda v: "-" if v is None else f"{v:.4f}"
                lines.append(f"| {model} | {k} | {row['n']} | {fmt(row['top1'])} | {fmt(row['coverage'])} | {fmt(row['precision'])} | {fmt(row['absent_act'])} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark grounding models.")
    ap.add_argument("--model", action="append", default=[], help="prior, bundled, or a model .json; repeatable")
    ap.add_argument("--synthetic", default=None)
    ap.add_argument("--androidcontrol", default=None, help="directory of converted AndroidControl steps")
    ap.add_argument("--split", default="test")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    groups: dict[str, list[dict]] = {}
    if a.synthetic:
        groups["synthetic (unseen apps)"] = list(synthetic(a.synthetic))
    if a.androidcontrol:
        groups[f"androidcontrol {a.split}"] = list(androidcontrol(a.androidcontrol, a.split))
    if not groups:
        raise SystemExit("give --synthetic and/or --androidcontrol")
    results = {m: run(m, groups) for m in (a.model or ["prior", "bundled"])}
    if a.json:
        with open(a.json, "w", encoding="utf-8", newline="\n") as f:
            json.dump(results, f, indent=1)
    print(table(results))
    for m, res in results.items():
        print(f"\n{m}: threshold {res['threshold']}, Python grounding latency per screen {res['latency_ms']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
