#!/usr/bin/env python3
"""Train the grounding scorer from samples.

Input: one or more JSONL files (optionally gzipped) written by `python -m reflex_grounder.build`, or recorded by an app that runs the
grounder: a header line naming the features, then one sample per line with the feature rows of every candidate on a screen and the
index of the right one (-1: the target was not on that screen).

Model: logit = bias + w . x per candidate; softmax over the screen's candidates plus a fixed "none" option of logit 0, exactly as
GroundingScorer computes it on the device. Trained full-batch with Adam on the weighted log loss (convex, so the result does not depend
on initialization), with L2 on the weights. Safety bounds keep the weights that guard against wrong taps (role mismatch, disabled,
passive text, ...) from being trained away.

Validation holds out whole apps (the app hash in each sample), so the reported numbers are for apps the model has not seen.
The acceptance threshold (minConfidence) is the lowest probability at which validation precision reaches --target-precision: below it
the device escalates to the planner instead of acting.

Usage:
  python -m reflex_grounder.trainer build/train.jsonl --out model/grounder.json --target-precision 0.999
  python -m reflex_grounder.trainer a.jsonl b.jsonl.gz --out model.json --target-precision 0.99 --teacher-weight 3

Needs numpy. Writes the model file and prints a JSON report to stdout.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from dataclasses import dataclass, field

import numpy as np

FORMAT = "eidas.reflex.grounder"         # kept: the Eidas app reads these files unchanged
SAMPLE_FORMAT = "eidas.reflex.samples"


@dataclass
class Dataset:
    features: list[str]
    feature_set: str
    rows: np.ndarray        # [R, F] every candidate of every sample, concatenated
    starts: np.ndarray      # [N] index in rows where each sample's candidates begin
    counts: np.ndarray      # [N] number of candidates per sample
    labels: np.ndarray      # [N] index within the sample, -1 = none
    weights: np.ndarray     # [N] per-sample loss weight
    apps: list[str]         # [N] app hash per sample
    sources: list[str] = field(default_factory=list)  # [N] where each sample came from (a synthetic kind, androidcontrol, ...)

    @property
    def size(self) -> int:
        return len(self.labels)

    def subset(self, idx: np.ndarray) -> "Dataset":
        idx = np.asarray(idx, dtype=np.int64)
        parts = [self.rows[self.starts[i]:self.starts[i] + self.counts[i]] for i in idx]
        counts = self.counts[idx]
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64) if len(idx) else np.zeros(0, np.int64)
        rows = np.concatenate(parts) if parts else np.zeros((0, self.rows.shape[1]))
        return Dataset(self.features, self.feature_set, rows, starts, counts, self.labels[idx], self.weights[idx], [self.apps[i] for i in idx],
                       [self.sources[i] if self.sources else "" for i in idx])


def load(paths: list[str], teacher_weight: float, source_weights: dict[str, float] | None = None) -> Dataset:
    features: list[str] | None = None
    feature_set: str | None = None
    rows, starts, counts, labels, weights, apps, sources = [], [], [], [], [], [], []
    total = 0
    for path in paths:
        with (gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")) as f:
            for n, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                o = json.loads(line)
                if o.get("format") == SAMPLE_FORMAT:
                    if features is None:
                        features, feature_set = o["features"], o["featureSet"]
                    elif o["features"] != features:
                        raise SystemExit(f"{path}:{n}: feature list differs from the first file; train one feature set at a time")
                    continue
                if features is None:
                    raise SystemExit(f"{path}:{n}: sample before any header line")
                if o["featureSet"] != feature_set:
                    raise SystemExit(f"{path}:{n}: sample of feature set {o['featureSet']}, header says {feature_set}")
                r = o["rows"]
                if not r or any(len(x) != len(features) for x in r):
                    raise SystemExit(f"{path}:{n}: rows do not match the {len(features)} features")
                label = int(o["label"])
                if label < -1 or label >= len(r):
                    raise SystemExit(f"{path}:{n}: label {label} out of range for {len(r)} candidates")
                starts.append(total)
                counts.append(len(r))
                total += len(r)
                rows.append(np.asarray(r, dtype=np.float64))  # per-sample arrays: a flat list of floats costs ~30x the memory
                labels.append(label)
                src = o.get("source", "")
                weights.append((source_weights or {}).get(src, teacher_weight if src == "teacher" else 1.0))
                apps.append(o.get("app", ""))
                sources.append(o.get("source", ""))
    if features is None or feature_set is None or not labels:
        raise SystemExit("no samples found")
    x = np.concatenate(rows)
    if not np.all(np.isfinite(x)) or x.min() < 0 or x.max() > 1:
        raise SystemExit("feature values must be finite and within [0, 1]")
    return Dataset(features, feature_set, x, np.asarray(starts, np.int64), np.asarray(counts, np.int64),
                   np.asarray(labels, np.int64), np.asarray(weights, np.float64), apps, sources)


def segment_probs(d: Dataset, w: np.ndarray, b: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-row probability and per-sample 'none' probability, with the same stabilization as the device (max over logits and 0)."""
    z = d.rows @ w + b
    seg = np.repeat(np.arange(d.size), d.counts)
    m = np.maximum(np.maximum.reduceat(z, d.starts), 0.0) if d.size else np.zeros(0)
    e = np.exp(z - m[seg])
    none = np.exp(-m)
    total = np.add.reduceat(e, d.starts) + none
    return e / total[seg], none / total


def loss_and_grad(d: Dataset, w: np.ndarray, b: float, l2: float) -> tuple[float, np.ndarray, float]:
    p, none = segment_probs(d, w, b)
    seg = np.repeat(np.arange(d.size), d.counts)
    sw = d.weights / d.weights.sum()
    pos = d.labels >= 0
    p_label = np.where(pos, p[np.minimum(d.starts + np.maximum(d.labels, 0), len(p) - 1)], none)
    loss = -np.sum(sw * np.log(np.clip(p_label, 1e-12, 1.0))) + 0.5 * l2 * float(w @ w)
    coef = p.copy()
    coef[(d.starts + d.labels)[pos]] -= 1.0
    coef *= sw[seg]
    gw = d.rows.T @ coef + l2 * w
    gb = float(coef.sum())
    return float(loss), gw, gb


# Safety bounds on weights the data alone may not hold up: a contradiction ("Cancel" asked, "OK" shown), a disabled or off-screen
# element must always count against a candidate, and a feature the generated data is biased on must not turn into a penalty.
DEFAULT_BOUNDS: dict[str, tuple[float, float]] = {
    "concept_conflict": (-math.inf, -4.0),
    "disabled": (-math.inf, -2.0),
    "offscreen": (-math.inf, -1.5),
    "role_mismatch": (-math.inf, 0.0),
    # typing goes into an input: a button that names the field ("Send message" for the message box) is never it
    "field_miss": (-math.inf, -8.0),
    "exact": (0.0, math.inf),
    "focused": (0.0, 1.0),
    # a sentence about the action ("Save changes?") is never the control; dialogs that echo their button are too rare to teach it
    "passive_text": (-math.inf, -3.0),
    # the element names an action the query does not ("Add to cart" when "cart" is asked): another control, not a wording of it
    "extra_concept": (-math.inf, -3.0),
    # a word of the query the element lacks: "add alarm" must not land on "Add network" just because both add
    "missing_word": (-math.inf, -10.0),
}


def bounds_for(features: list[str], spec: dict[str, tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    lo = np.array([spec.get(f, (-math.inf, math.inf))[0] for f in features])
    hi = np.array([spec.get(f, (-math.inf, math.inf))[1] for f in features])
    return lo, hi


def train(d: Dataset, l2: float, epochs: int, lr: float, bounds: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[np.ndarray, float]:
    f = d.rows.shape[1]
    w, b = np.zeros(f), 0.0
    if bounds is not None:
        w = np.clip(w, *bounds)
    mw, vw, mb, vb = np.zeros(f), np.zeros(f), 0.0, 0.0
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, epochs + 1):
        _, gw, gb = loss_and_grad(d, w, b, l2)
        mw = b1 * mw + (1 - b1) * gw
        vw = b2 * vw + (1 - b2) * gw * gw
        mb = b1 * mb + (1 - b1) * gb
        vb = b2 * vb + (1 - b2) * gb * gb
        w -= lr * (mw / (1 - b1 ** t)) / (np.sqrt(vw / (1 - b2 ** t)) + eps)
        b -= lr * (mb / (1 - b1 ** t)) / (math.sqrt(vb / (1 - b2 ** t)) + eps)
        if bounds is not None:
            w = np.clip(w, *bounds)  # projected step: the bounds hold after every update
    return w, b


def predictions(d: Dataset, w: np.ndarray, b: float) -> tuple[np.ndarray, np.ndarray]:
    """Per sample: index of the best candidate and its probability (what the device would accept or not)."""
    p, _ = segment_probs(d, w, b)
    best = np.zeros(d.size, np.int64)
    conf = np.zeros(d.size)
    for i in range(d.size):
        s = p[d.starts[i]:d.starts[i] + d.counts[i]]
        best[i] = int(np.argmax(s))
        conf[i] = float(s[best[i]])
    return best, conf


def evaluate(d: Dataset, w: np.ndarray, b: float, threshold: float) -> dict[str, float]:
    best, conf = predictions(d, w, b)
    pos = d.labels >= 0
    right = pos & (best == d.labels)
    accepted = conf >= threshold
    out = {
        "samples": float(d.size),
        "top1": float(right[pos].mean()) if pos.any() else float("nan"),
        "accepted": float(accepted.mean()),
        # an acceptance on a screen without the target, or of the wrong element, is a wrong action
        "precision": float((accepted & right).sum() / accepted.sum()) if accepted.any() else 1.0,
        "coverage": float((accepted & right)[pos].mean()) if pos.any() else 0.0,
        "false_accept_on_absent": float(accepted[~pos].mean()) if (~pos).any() else 0.0,
        "loss": loss_and_grad(d, w, b, 0.0)[0],
        "ece": ece(conf, right),
    }
    return out


def ece(conf: np.ndarray, right: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error of the accepted-candidate probability."""
    if len(conf) == 0:
        return 0.0
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(conf[m].mean() - right[m].mean())
    return float(total)


def pick_threshold(d: Dataset, w: np.ndarray, b: float, target: float, max_absent: float = 1.0) -> float:
    """Lowest threshold whose accepted predictions reach the target precision and that acts on at most [max_absent] of the screens
    without the target; 0.99 if none does (be cautious, not wrong)."""
    best, conf = predictions(d, w, b)
    right = (d.labels >= 0) & (best == d.labels)
    absent = d.labels < 0
    for t in np.round(np.arange(0.50, 0.995, 0.01), 2):
        accepted = conf >= t
        if accepted.sum() < max(5, int(0.01 * d.size)) or (accepted & right).sum() / accepted.sum() < target:
            continue
        if absent.any() and accepted[absent].mean() > max_absent:
            continue
        return float(t)
    return 0.99


def raise_for_sources(d: Dataset, w: np.ndarray, b: float, threshold: float, minimums: dict[str, float]) -> float:
    """Raise [threshold] until each named source's validation precision reaches its minimum (real screens kept as careful as before
    when the clean synthetic labels alone would allow a lower one); 0.99 at most."""
    for src, low in sorted(minimums.items()):
        part = d.subset(np.array([i for i, s in enumerate(d.sources) if s == src], np.int64))
        if part.size == 0:
            continue
        best, conf = predictions(part, w, b)
        right = (part.labels >= 0) & (best == part.labels)
        t = threshold
        while t < 0.99:
            accepted = conf >= t
            if accepted.sum() == 0 or (accepted & right).sum() / accepted.sum() >= low:
                break
            t = round(t + 0.01, 2)
        threshold = max(threshold, t)
    return threshold


def split_by_app(d: Dataset, share: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    apps = sorted(set(d.apps))
    if len(apps) >= 3:
        rng.shuffle(apps)
        held = set(apps[:max(1, round(len(apps) * share))])
        val = np.array([i for i, a in enumerate(d.apps) if a in held], np.int64)
        tr = np.array([i for i, a in enumerate(d.apps) if a not in held], np.int64)
        return tr, val
    # too few apps to hold any out: fall back to a random split (reported, since it overstates generalization)
    idx = rng.permutation(d.size)
    cut = max(1, int(d.size * share))
    return idx[cut:], idx[:cut]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("samples", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--target-precision", type=float, default=0.98)
    ap.add_argument("--max-absent-accept", type=float, default=1.0,
                    help="highest share of validation screens without the target on which the model may still act (default: no cap)")
    ap.add_argument("--calibrate-exclude", action="append", default=[], metavar="SOURCE",
                    help="pick the threshold without the validation samples of this source (one whose labels are noisy); repeatable")
    ap.add_argument("--source-weight", action="append", default=[], metavar="SOURCE=W",
                    help="loss weight of the samples of one source, e.g. androidcontrol=0.5 for noisy labels; repeatable")
    ap.add_argument("--source-min-precision", action="append", default=[], metavar="SOURCE=P",
                    help="raise the threshold until this source's validation precision is at least P, e.g. androidcontrol=0.98; repeatable")
    ap.add_argument("--l2", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--val-share", type=float, default=0.2)
    ap.add_argument("--teacher-weight", type=float, default=3.0, help="loss weight of samples labelled by the planner")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--bound", action="append", default=[], metavar="NAME=LO:HI",
                    help="override or add a weight bound (empty side = unbounded), e.g. focused=0:1")
    ap.add_argument("--no-bounds", action="store_true", help="train without the default safety bounds")
    a = ap.parse_args(argv)

    source_weights = {k: float(v) for k, _, v in (x.partition("=") for x in a.source_weight)}
    d = load(a.samples, a.teacher_weight, source_weights)
    tr, val = split_by_app(d, a.val_share, a.seed)
    train_set, val_set = d.subset(tr), d.subset(val)
    spec = {} if a.no_bounds else {k: v for k, v in DEFAULT_BOUNDS.items() if k in d.features}
    for item in a.bound:
        name, _, rng = item.partition("=")
        lo, _, hi = rng.partition(":")
        spec[name] = (float(lo) if lo else -math.inf, float(hi) if hi else math.inf)
    unknown = sorted(set(spec) - set(d.features))
    if unknown:
        raise SystemExit(f"bounds for unknown features: {', '.join(unknown)}")
    w, b = train(train_set, a.l2, a.epochs, a.lr, bounds_for(d.features, spec))
    calib = val_set
    if a.calibrate_exclude:
        calib = val_set.subset(np.array([i for i, src in enumerate(val_set.sources) if src not in set(a.calibrate_exclude)], np.int64))
    threshold = pick_threshold(calib, w, b, a.target_precision, a.max_absent_accept)
    minimums = {k: float(v) for k, _, v in (x.partition("=") for x in a.source_min_precision)}
    threshold = raise_for_sources(val_set, w, b, threshold, minimums)
    m_val = evaluate(val_set, w, b, threshold)
    m_train = evaluate(train_set, w, b, threshold)
    model = {
        "format": FORMAT,
        "version": 1,
        "featureSet": d.feature_set,
        "features": d.features,
        "weights": [round(float(x), 6) for x in w],
        "bias": round(float(b), 6),
        "minConfidence": threshold,
        "source": f"trained:{d.size} samples, {len(set(d.apps))} apps",
        "metrics": {f"val_{k}": round(v, 6) for k, v in m_val.items() if math.isfinite(v)}
        | {f"train_{k}": round(v, 6) for k, v in m_train.items() if math.isfinite(v)},
    }
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(model, f, indent=1)
        f.write("\n")
    by_source = {}
    for src in sorted(set(val_set.sources)):
        part = val_set.subset(np.array([i for i, x in enumerate(val_set.sources) if x == src], np.int64))
        by_source[src or "unknown"] = {k: round(v, 4) for k, v in evaluate(part, w, b, threshold).items() if k != "loss" and math.isfinite(v)}
    report = {"out": a.out, "threshold": threshold, "apps_held_out": len(set(val_set.apps)), "validation": m_val,
              "validation_by_source": by_source, "train": m_train,
              "weights": dict(zip(d.features, model["weights"]))}
    json.dump(report, sys.stdout, indent=1)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
