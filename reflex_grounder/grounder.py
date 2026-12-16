"""Linear grounding scorer with a listwise softmax that includes a "none of these" option, and the grounder that applies it.

    from reflex_grounder import Grounder, Query
    g = Grounder()                       # the bundled model
    r = g.ground(Query("Send"), elements)
    r.accepted                           # the element dict to act on, or None when not sure
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

from .features import NAMES, SET_ID, SIZE, Query, QueryIndex, ScreenIndex, compute

FORMAT = "eidas.reflex.grounder"
DEFAULT_MIN_CONFIDENCE = 0.80
KEEP = 5
AMBIGUOUS_SECOND = 0.2

PRIOR_WEIGHTS = {
    "exact": 4.5, "exact_hint": 3.0, "prefix": 1.0, "contains": 1.2, "contained": 0.8,
    "token_jaccard": 1.5, "token_recall": 1.5, "trigram": 1.5, "len_ratio": 0.5,
    "concept": 5.0, "concept_conflict": -6.0, "resid": 5.0,
    "role_match": 2.5, "role_mismatch": -4.0, "actionable": 1.2,
    "field_fit": 2.5, "field_miss": -5.0, "disabled": -2.5,
    "duplicate": -1.0, "area": -1.5, "empty_name": -1.0, "near": 4.0, "focused": 0.3, "offscreen": -3.0,
    "passive_text": -4.0, "extra_concept": -1.0,
    # half the query's words missing ("add alarm" vs "Add network") must sink a shared verb
    "missing_word": -10.0,
}
PRIOR_BIAS = -3.5


@dataclass
class Scorer:
    weights: list[float]
    bias: float
    min_confidence: float = DEFAULT_MIN_CONFIDENCE
    source: str = ""
    unknown_features: list[str] = field(default_factory=list)

    def logit(self, x: list[float]) -> float:
        return self.bias + sum(w * v for w, v in zip(self.weights, x))

    @staticmethod
    def from_model(m: dict) -> "Scorer":
        if m.get("format", FORMAT) != FORMAT:
            raise ValueError(f"not a grounder model: {m.get('format')}")
        if len(m["features"]) != len(m["weights"]):
            raise ValueError("features and weights differ in length")
        mc = float(m.get("minConfidence", DEFAULT_MIN_CONFIDENCE))
        if not 0.0 <= mc <= 1.0:
            raise ValueError("minConfidence out of range")
        by_name = dict(zip(m["features"], m["weights"]))
        w = [float(by_name.get(n, 0.0)) for n in NAMES]
        if not all(math.isfinite(v) for v in w) or not math.isfinite(m["bias"]):
            raise ValueError("non-finite weight")
        return Scorer(w, float(m["bias"]), mc, m.get("source", ""), [f for f in m["features"] if f not in NAMES])

    @staticmethod
    def load(path: str | Path) -> "Scorer":
        return Scorer.from_model(json.loads(Path(path).read_text(encoding="utf-8")))

    @staticmethod
    def bundled() -> "Scorer":
        return Scorer.from_model(json.loads(resources.files("reflex_grounder").joinpath("grounder.json").read_text(encoding="utf-8")))

    @staticmethod
    def prior() -> "Scorer":
        return Scorer([PRIOR_WEIGHTS[n] for n in NAMES], PRIOR_BIAS, DEFAULT_MIN_CONFIDENCE, "prior")


def softmax_with_none(logits: list[float]) -> list[float]:
    """Probabilities of each logit and, last, of a "none" option with logit 0."""
    m = max([0.0] + list(logits))
    ex = [math.exp(l - m) for l in logits]
    z = math.exp(-m) + sum(ex)
    return [v / z for v in ex] + [math.exp(-m) / z]


@dataclass
class Candidate:
    element: dict
    logit: float
    probability: float
    features: list[float]


@dataclass
class Grounding:
    query: Query
    ranked: list[Candidate]
    none: float
    threshold: float
    rows: list[list[float]]
    row_elements: list[dict]

    @property
    def best(self) -> Candidate | None:
        return self.ranked[0] if self.ranked else None

    @property
    def accepted(self) -> dict | None:
        b = self.best
        return b.element if b is not None and b.probability >= self.threshold else None

    @property
    def confidence(self) -> float:
        return self.best.probability if self.best else 0.0

    @property
    def ambiguous(self) -> bool:
        return (self.accepted is None and len(self.ranked) >= 2 and self.ranked[1].probability >= AMBIGUOUS_SECOND
                and self.none < self.ranked[0].probability)


class Grounder:
    def __init__(self, scorer: Scorer | None = None, threshold: float | None = None):
        self.scorer = scorer or Scorer.bundled()
        self.threshold = self.scorer.min_confidence if threshold is None else threshold
        self._cached: tuple[int, ScreenIndex] | None = None

    def index(self, elements: list[dict]) -> ScreenIndex:
        if self._cached is not None and self._cached[0] == id(elements) and self._cached[1].elements is elements:
            return self._cached[1]
        idx = ScreenIndex(elements)
        self._cached = (id(elements), idx)
        return idx

    def ground(self, query: Query, elements: list[dict]) -> Grounding:
        idx = self.index(elements)
        q = QueryIndex(query)
        n = len(idx.candidates)
        if n == 0 or (not q.norm and query.near is None):
            return Grounding(query, [], 1.0, self.threshold, [], [])
        rows = [compute(q, e, idx) for e in idx.candidates]
        logits = [self.scorer.logit(x) for x in rows]
        p = softmax_with_none(logits)
        order = sorted(range(n), key=lambda i: -logits[i])
        ranked = [Candidate(idx.candidates[i].element, logits[i], p[i], rows[i]) for i in order[:KEEP]]
        return Grounding(query, ranked, p[n], self.threshold, rows, [c.element for c in idx.candidates])


__all__ = ["Grounder", "Grounding", "Candidate", "Scorer", "Query", "softmax_with_none", "NAMES", "SET_ID", "SIZE", "FORMAT"]
