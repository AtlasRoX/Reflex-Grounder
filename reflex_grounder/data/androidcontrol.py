"""Streams AndroidControl (Google Research, Apache 2.0) shards into compact step records, without keeping screenshots.

Each output line is one action step:
  {"episode": id, "step": i, "goal": ..., "instruction": low-level step instruction, "action": {...},
   "width": px, "height": px, "elements": [...], "target": index of the element at the tap point or null}

Screenshots are dropped on the fly, so the 50 GB dataset becomes about 80 MB of gzipped element tables. The shard is read straight from the
public bucket over HTTPS and is never written to disk.

    python -m reflex_grounder.data.androidcontrol --out datasets/androidcontrol --shards 0-19
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
import urllib.request
from typing import Any, BinaryIO, Iterator

from .a11y import elements, forest
from .wire import example_features, tfrecords

BUCKET = "https://storage.googleapis.com/gresearch/android_control/"
SHARDS = 20
KEYS = {"episode_id", "goal", "accessibility_trees", "screenshot_widths", "screenshot_heights", "actions", "step_instructions"}


def shard_url(i: int) -> str:
    return f"{BUCKET}android_control-{i:05d}-of-{SHARDS:05d}"


def target_at(els: list[dict], x: float, y: float) -> int | None:
    """The element a tap at pixel (x, y) lands on: the smallest tappable one containing the point, else the smallest containing it."""
    hits = [(i, e) for i, e in enumerate(els) if e["px"][0] <= x <= e["px"][2] and e["px"][1] <= y <= e["px"][3]]
    if not hits:
        return None
    area = lambda e: (e["px"][2] - e["px"][0]) * (e["px"][3] - e["px"][1])
    tappable = [h for h in hits if h[1]["clickable"] or h[1]["longClickable"] or h[1]["editable"]]
    return min(tappable or hits, key=lambda h: area(h[1]))[0]


def steps(stream: BinaryIO) -> Iterator[dict]:
    for record in tfrecords(stream):
        f = example_features(record, KEYS)
        # a few episodes have no actions (the demonstrator stopped at once); they hold no step to learn from
        if not f.get("actions") or not f.get("accessibility_trees") or not f.get("episode_id"):
            continue
        episode = int(f["episode_id"][0])
        goal = f["goal"][0].decode("utf-8", "replace")
        trees = f["accessibility_trees"]
        widths, heights = f["screenshot_widths"], f["screenshot_heights"]
        actions = [json.loads(a) for a in f["actions"]]
        instructions = [s.decode("utf-8", "replace") for s in f["step_instructions"]]
        for i, action in enumerate(actions):
            if i >= len(trees) or i >= len(widths) or i >= len(heights):
                break
            w, h = int(widths[i]), int(heights[i])
            els = elements(forest(trees[i]), w, h)
            target = None
            if action.get("action_type") in ("click", "long_press"):
                target = target_at(els, float(action["x"]), float(action["y"]))
            yield {"episode": episode, "step": i, "goal": goal, "instruction": instructions[i] if i < len(instructions) else "",
                   "action": action, "width": w, "height": h, "elements": els, "target": target}


def open_shard(i: int) -> Any:
    resp = urllib.request.urlopen(urllib.request.Request(shard_url(i), headers={"User-Agent": "reflex-grounder-dataset-tool"}), timeout=120)
    return gzip.GzipFile(fileobj=resp)


def convert(i: int, out_dir: str, limit: int | None = None) -> None:
    path = os.path.join(out_dir, f"steps-{i:05d}.jsonl.gz")
    if os.path.exists(path) and limit is None:
        print(f"shard {i}: already converted", file=sys.stderr)
        return
    tmp = path + ".part"
    t0, n, episodes, last = time.time(), 0, set(), None
    with gzip.open(tmp, "wt", encoding="utf-8") as out:
        for s in steps(open_shard(i)):
            if limit is not None and len(episodes) >= limit and s["episode"] not in episodes:
                break
            episodes.add(s["episode"])
            out.write(json.dumps(s, ensure_ascii=False, separators=(",", ":")) + "\n")
            n += 1
            if time.time() - (last or t0) > 60:
                last = time.time()
                print(f"shard {i}: {len(episodes)} episodes, {n} steps, {last - t0:.0f}s", file=sys.stderr)
    os.replace(tmp, path)
    print(f"shard {i}: {len(episodes)} episodes, {n} steps in {time.time() - t0:.0f}s -> {path}", file=sys.stderr)


def fetch_splits(out_dir: str) -> None:
    for name in ("splits.json", "test_subsplits.json"):
        with urllib.request.urlopen(BUCKET + name, timeout=60) as r, open(os.path.join(out_dir, name), "wb") as f:
            f.write(r.read())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--shards", default="0-19", help="e.g. 0-19 or 3 or 0,5,7")
    ap.add_argument("--limit-episodes", type=int, default=None, help="stop each shard after this many episodes (probing)")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    fetch_splits(a.out)
    ids: list[int] = []
    for part in a.shards.split(","):
        lo, _, hi = part.partition("-")
        ids.extend(range(int(lo), int(hi or lo) + 1))
    for i in ids:
        for attempt in range(1, 6):
            try:
                convert(i, a.out, a.limit_episodes)
                break
            except (OSError, EOFError, ValueError) as e:  # network drops: the stream cannot resume mid-gzip, so the shard starts over
                print(f"shard {i}: attempt {attempt} failed: {e!r}", file=sys.stderr)
                time.sleep(10 * attempt)
        else:
            print(f"shard {i}: giving up", file=sys.stderr)


if __name__ == "__main__":
    main()
