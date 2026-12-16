"""Grounding cases from the two data sources, in one shape, and the training samples made from them.

A case is {"query": Query, "elements": [...], "target": index in elements or None, "kind": str, "app": str, "split": str,
"subsplits": [str]}. A target of None means the thing asked for is not on the screen.
"""
from __future__ import annotations

import glob
import gzip
import hashlib
import json
import os
from collections import Counter
from typing import Iterator

from ..features import NAMES, SET_ID, Query, QueryIndex, ScreenIndex, compute, cx, cy
from .instructions import extract

SIGNAL = [NAMES.index(n) for n in ("exact", "exact_hint", "prefix", "contains", "contained", "token_jaccard", "token_recall", "trigram",
                                   "concept", "resid", "role_match", "near")]
MIN_SIGNAL = 0.3
DECIMALS = 4


def _open(path: str):
    return gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")


def _query(o: dict) -> Query:
    return Query(o.get("text") or "", o.get("role"), bool(o.get("field")), o.get("near"))


def synthetic(path: str, split: str = "synthetic") -> Iterator[dict]:
    """Cases exported by the Eidas generator (`reflexSynth parity`): each line has kind and target."""
    with _open(path) as f:
        for n, line in enumerate(f):
            if not line.strip():
                continue
            o = json.loads(line)
            if "kind" not in o:
                continue
            yield {"query": _query(o["query"]), "elements": o["elements"], "target": o.get("target"), "kind": o["kind"],
                   "app": f"synthetic-{n // 5}", "split": split, "subsplits": []}


def _app_hash(package: str) -> str:
    return hashlib.sha256(package.encode("utf-8")).hexdigest()[:12]


def androidcontrol(directory: str, split: str | None = None, stats: Counter | None = None) -> Iterator[dict]:
    """Click steps of AndroidControl whose instruction names a target in words (see `instructions.extract`)."""
    splits = json.load(open(os.path.join(directory, "splits.json"), encoding="utf-8"))
    by_episode = {int(e): s for s, eps in splits.items() for e in eps}
    sub = json.load(open(os.path.join(directory, "test_subsplits.json"), encoding="utf-8"))
    subs_of: dict[int, list[str]] = {}
    for name, eps in sub.items():
        for e in eps:
            subs_of.setdefault(int(e), []).append(name)
    stats = stats if stats is not None else Counter()
    for path in sorted(glob.glob(os.path.join(directory, "steps-*.jsonl.gz"))):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                s = json.loads(line)
                ep_split = by_episode.get(int(s["episode"]), "unsplit")
                if split is not None and ep_split != split:
                    continue
                if s["action"].get("action_type") not in ("click", "long_press"):
                    continue
                stats["clicks"] += 1
                if s["target"] is None:
                    stats["no element at tap point"] += 1
                    continue
                ex = extract(s["instruction"])
                if ex.query is None:
                    stats[f"instruction {ex.reason}"] += 1
                    continue
                els = s["elements"]
                pkg = els[s["target"]].get("package") or next((e.get("package") for e in els if e.get("package")), "")
                stats["cases"] += 1
                yield {"query": ex.query, "elements": els, "target": s["target"], "kind": "androidcontrol", "app": _app_hash(pkg),
                       "split": ep_split, "subsplits": subs_of.get(int(s["episode"]), []), "instruction": s["instruction"]}


def inside(e: dict, target: dict) -> bool:
    """Acting on [e] (tapping its centre) lands on [target]: the AndroidControl notion of a correct element."""
    b = target["bounds"]
    return b[0] <= cx(e) <= b[2] and b[1] <= cy(e) <= b[3]


def to_sample(case: dict, keep_unlearnable: bool = False, equivalents: bool = True) -> dict | None:
    """Feature rows of every candidate and the label (index among the candidates; -1 = not on screen), or None when unusable.

    With [equivalents], other candidates whose centre lies inside the target (a label inside its tappable row) are dropped from the
    rows, since tapping them is also right and a single-label loss would punish them.
    """
    idx = ScreenIndex(case["elements"])
    q = QueryIndex(case["query"])
    if not idx.candidates or (not q.norm and case["query"].near is None):
        return None
    target = case["elements"][case["target"]] if case["target"] is not None else None
    label = -1
    keep = []
    for i, c in enumerate(idx.candidates):
        if target is not None and c.element is target:
            label = len(keep)
        elif target is not None and equivalents and inside(c.element, target):
            continue
        keep.append(c)
    if target is not None and label < 0:
        return None  # the target is not a candidate (too small or not meaningful): the label would say "absent", which is wrong
    rows = [[round(v, DECIMALS) for v in compute(q, c, idx)] for c in keep]
    if label >= 0 and not keep_unlearnable and max(rows[label][i] for i in SIGNAL) < MIN_SIGNAL:
        return None
    return {"featureSet": SET_ID, "rows": rows, "label": label, "source": case["kind"], "app": case["app"]}


def header() -> dict:
    return {"featureSet": SET_ID, "features": NAMES, "format": "eidas.reflex.samples"}
