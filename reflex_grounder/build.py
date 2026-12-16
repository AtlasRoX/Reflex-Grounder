"""Builds trainer samples from cases.

    python -m reflex_grounder.build --out build/train.jsonl \\
        --synthetic data/synthetic-train.jsonl.gz --androidcontrol datasets/androidcontrol --split train
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

from .data.cases import androidcontrol, header, synthetic, to_sample


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build grounding trainer samples from synthetic and AndroidControl cases.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--synthetic", action="append", default=[], help="synthetic case file (.jsonl or .jsonl.gz); repeatable")
    ap.add_argument("--androidcontrol", default=None, help="directory of converted AndroidControl steps")
    ap.add_argument("--split", default="train", help="AndroidControl split to read (train, validation, test)")
    ap.add_argument("--keep-unlearnable", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    counts: Counter = Counter()
    stats: Counter = Counter()
    with open(a.out, "w", encoding="utf-8", newline="\n") as out:
        out.write(json.dumps(header()) + "\n")
        sources = [synthetic(p) for p in a.synthetic]
        if a.androidcontrol:
            sources.append(androidcontrol(a.androidcontrol, a.split, stats))
        for src in sources:
            for case in src:
                s = to_sample(case, keep_unlearnable=a.keep_unlearnable, equivalents=case["kind"] == "androidcontrol")
                if s is None:
                    counts[f"skipped {case['kind']}"] += 1
                    continue
                out.write(json.dumps(s, separators=(",", ":")) + "\n")
                counts[case["kind"]] += 1
    print(json.dumps({"out": a.out, "samples": dict(counts), "androidcontrol": dict(stats)}, indent=1), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
