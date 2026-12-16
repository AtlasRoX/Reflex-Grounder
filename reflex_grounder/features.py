"""The feature vector of one (query, element) pair. Every feature is in [0, 1]; NAMES fixes the order.

An element is a dict with the keys an Android accessibility reader produces (see `reflex_grounder.data.a11y`):
  role, name, bounds [l, t, r, b] on a 0-999 scale, resourceId, clickable, editable, scrollable, longClickable, hint, focused,
  placeholder, states (list; "disabled" counts).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from . import text as tn
from .concepts import concepts_of, opposed, phrases_of

NAMES: list[str] = [
    "exact", "exact_hint", "prefix", "contains", "contained", "token_jaccard", "token_recall", "trigram", "len_ratio",
    "concept", "concept_conflict", "resid", "role_match", "role_mismatch", "actionable", "field_fit", "field_miss", "disabled",
    "duplicate", "area", "empty_name", "near", "focused", "offscreen", "passive_text", "extra_concept",
    "missing_word",
]
SIZE = len(NAMES)


def _java_hash(s: str) -> int:
    """java.lang.String.hashCode over UTF-16 code units, as an unsigned 32-bit value."""
    data = s.encode("utf-16-be")
    h = 0
    for i in range(0, len(data), 2):
        h = (31 * h + int.from_bytes(data[i:i + 2], "big")) & 0xFFFFFFFF
    return h


SET_ID = "g1-" + format(_java_hash(",".join(NAMES)), "x")

ROW_WEIGHT = 0.15
ROW_TOLERANCE = 20.0
SAME_EDGE = 20
NOT_OWNED = 0.3


@dataclass(frozen=True)
class Query:
    """What to act on: [text] names it; [role] narrows the widget kind; [field] means typing; [near] a disambiguating label."""
    text: str
    role: str | None = None
    field: bool = False
    near: str | None = None


class QueryIndex:
    def __init__(self, q: Query):
        self.query = q
        self.norm = tn.normalize(q.text)
        self.tokens = set(tn.tokens_of_normalized(self.norm))
        self.concepts = concepts_of(self.norm)
        r = (q.role or "").strip().lower()
        self.role = r or None
        n = tn.normalize(q.near) if q.near is not None else ""
        self.near = n or None
        # the words that must be found on the target: the query's words less fillers
        self.content = [t for t in self.tokens if t not in FILLER]
        self.phrases = phrases_of(self.norm)


def actionable(e: dict) -> bool:
    return bool(e.get("clickable") or e.get("longClickable") or e.get("editable"))


def meaningful(e: dict) -> bool:
    return bool((e.get("name") or "").strip() or e.get("clickable") or e.get("editable") or e.get("scrollable"))


def without_echoes(all_: list["ElementText"]) -> list["ElementText"]:
    """Drops the texts that only echo a tappable element around them.

    A row or tab takes its name from the text inside it, and the text stays on screen too; as two candidates they split the
    probability, so the grounder abstained on the commonest layout there is. Tapping the text lands on the row anyway, so the row
    stands for both.
    """
    holders = [h for h in all_ if h.norm and actionable(h.element)]
    if not holders:
        return all_
    return [c for c in all_ if actionable(c.element) or not c.norm or not any(_echoes(c, h) for h in holders)]


def _echoes(text: "ElementText", holder: "ElementText") -> bool:
    b = holder.element["bounds"]
    x, y = cx(text.element), cy(text.element)
    return b[0] <= x <= b[2] and b[1] <= y <= b[3] and f" {text.norm} " in f" {holder.norm} "


def cx(e: dict) -> float:
    return (e["bounds"][0] + e["bounds"][2]) / 2.0


def cy(e: dict) -> float:
    return (e["bounds"][1] + e["bounds"][3]) / 2.0


class ElementText:
    def __init__(self, e: dict):
        self.element = e
        self.norm = tn.normalize(e.get("name") or "")
        ph = tn.normalize(e["placeholder"]) if e.get("placeholder") is not None else ""
        self.hint: str | None = ph or (self.norm if e.get("hint") else None)
        self.tokens = set(tn.tokens_of_normalized(self.norm)) | (set(tn.tokens_of_normalized(self.hint)) if self.hint is not None else set())
        self.id_tokens = set(tn.id_tokens(e.get("resourceId")))
        c = concepts_of(self.norm) | (concepts_of(self.hint) if self.hint is not None else set())
        if not self.norm and self.hint is None:
            c |= concepts_of(" ".join(tn.id_tokens(e.get("resourceId"))))
        self.concepts = c
        self.words = self.tokens | self.id_tokens
        # name and hint without spaces, so "wifi" is found in "Wi-Fi" ("wi fi")
        self.squashed = self.norm.replace(" ", "") + " " + (self.hint or "").replace(" ", "")
        # where each word of name and hint starts in squashed: a word found there must start at one ("cast" is not in "Podcasts")
        starts: set[int] = set()
        pos = 0
        for part in (self.norm, self.hint or ""):
            for w in part.split(" "):
                if w:
                    starts.add(pos)
                    pos += len(w)
            pos += 1
        self.word_starts = starts


def _height(e: dict) -> int:
    return max(1, e["bounds"][3] - e["bounds"][1])


def _same_height(a: dict, b: dict) -> bool:
    ha, hb = _height(a), _height(b)
    return min(ha, hb) / max(ha, hb) >= 0.85


class ScreenIndex:
    """Per-screen work done once and reused across queries."""

    def __init__(self, elements: list[dict]):
        self.elements = elements
        self.candidates = without_echoes([ElementText(e) for e in elements if meaningful(e) and len(e.get("bounds", [])) == 4])
        self._counts: dict[str, int] = {}
        for c in self.candidates:
            if c.norm:
                self._counts[c.norm] = self._counts.get(c.norm, 0) + 1
        self._near: dict[str, dict[int, float]] = {}

    def duplicates(self, e: ElementText) -> int:
        return 0 if not e.norm else self._counts.get(e.norm, 1) - 1

    def _siblings(self, labels: list[ElementText]) -> list[ElementText]:
        out = []
        for c in self.candidates:
            if not c.norm:
                continue
            for l in labels:
                lid = l.element.get("resourceId")
                if lid is not None:
                    ok = c.element.get("resourceId") == lid
                else:
                    ok = (c.element.get("role") == l.element.get("role") and bool(c.element.get("clickable")) == bool(l.element.get("clickable"))
                          and abs(c.element["bounds"][0] - l.element["bounds"][0]) <= SAME_EDGE and _same_height(c.element, l.element))
                if ok:
                    out.append(c)
                    break
        return out

    def nearness(self, near: str) -> dict[int, float]:
        """Closeness of each candidate (keyed by id()) to the elements labelled [near]; list rows by ownership."""
        if near in self._near:
            return self._near[near]
        labels = [c for c in self.candidates if c.norm == near or (len(near) >= 2 and near in c.norm)]
        result: dict[int, float] = {}
        if labels:
            label_ids = {id(l) for l in labels}
            others = [c for c in self.candidates if id(c) not in label_ids]
            d = {id(e): min(math.hypot(ROW_WEIGHT * (cx(e.element) - cx(l.element)), cy(e.element) - cy(l.element)) for l in labels) for e in others}
            if d:
                closest = min(d.values())
                by_distance = {k: (1.0 if v <= 0.0 else (closest / v) ** 2) for k, v in d.items()}
                siblings = self._siblings(labels)
                if len(siblings) < 2 or all(id(s) in label_ids for s in siblings):
                    result = by_distance
                else:
                    sib_ids = {id(s) for s in siblings}
                    result = {}
                    for e in others:
                        v = by_distance[id(e)]
                        if id(e) in sib_ids:
                            result[id(e)] = v
                            continue
                        above = [s for s in siblings if cy(s.element) <= cy(e.element) + ROW_TOLERANCE]
                        owner = None
                        for s in above:
                            if owner is None or cy(s.element) > cy(owner.element):
                                owner = s
                        result[id(e)] = 1.0 if owner is not None and id(owner) in label_ids else min(v, NOT_OWNED)
        self._near[near] = result
        return result

    def caption_only(self, label: str, q: QueryIndex) -> bool:
        for c in self.candidates:
            if (c.norm == label or c.hint == label) and actionable(c.element) \
                    and (not q.query.field or c.element.get("editable")) \
                    and (q.role is None or q.role in (c.element.get("role") or "").lower()):
                return False
        return True


def _area(e: dict) -> float:
    w = min(999, max(0, e["bounds"][2] - e["bounds"][0]))
    h = min(999, max(0, e["bounds"][3] - e["bounds"][1]))
    share = (w * h) / (999.0 * 999.0)
    return min(1.0, max(0.0, math.log(1.0 + 99.0 * share) / math.log(100.0)))


def _b(x: object) -> float:
    return 1.0 if x else 0.0


def compute(q: QueryIndex, e: ElementText, screen: ScreenIndex) -> list[float]:
    el = e.element
    name, qn = e.norm, q.norm
    non_empty = bool(name) and bool(qn)
    exact = non_empty and (name == qn or name.replace(" ", "") == qn.replace(" ", ""))
    out = [0.0] * SIZE
    out[0] = _b(exact)
    out[1] = _b(e.hint is not None and qn and e.hint == qn)
    out[2] = _b(non_empty and not exact and (name.startswith(qn) or qn.startswith(name)))
    out[3] = _b(non_empty and not exact and qn in name)
    out[4] = _b(non_empty and not exact and len(name) >= 2 and name in qn)
    out[5] = tn.jaccard(q.tokens, e.tokens)
    out[6] = tn.recall(q.tokens, e.tokens)
    out[7] = max(tn.trigram_dice(qn, name), tn.trigram_dice(qn, e.hint) if e.hint is not None else 0.0)
    out[8] = min(len(name), len(qn)) / max(len(name), len(qn)) if non_empty else 0.0
    passive = not actionable(el) and bool(name) and len(e.tokens) > len(q.tokens)
    out[9] = _b(not passive and any(c in e.concepts for c in q.concepts))
    out[10] = _b(opposed(q.concepts, e.concepts))
    out[11] = tn.recall(q.tokens, e.id_tokens - e.tokens)
    role = (el.get("role") or "").lower()
    out[12] = _b(q.role is not None and q.role in role)
    out[13] = _b(q.role is not None and q.role not in role)
    out[14] = _b(actionable(el))
    out[15] = _b(q.query.field and el.get("editable"))
    out[16] = _b(q.query.field and not el.get("editable"))
    out[17] = _b("disabled" in (el.get("states") or []))
    dup = screen.duplicates(e)
    out[18] = dup / (dup + 1.0)
    out[19] = _area(el)
    out[20] = _b(not name and e.hint is None and not e.id_tokens)
    label = q.near if q.near is not None else (qn if qn and (q.query.field or not name) and screen.caption_only(qn, q) else None)
    out[21] = screen.nearness(label).get(id(e), 0.0) if label is not None else 0.0
    out[22] = _b(el.get("focused"))
    out[23] = _b(not (0.0 <= cx(el) <= 999.0) or not (0.0 <= cy(el) <= 999.0))
    out[24] = _b(passive)
    out[25] = _b(any(c not in q.concepts for c in e.concepts))
    out[26] = _missing(q, e)
    return out


# Words that name no target: articles, possessives and widget words a planner adds ("the Save button").
FILLER = frozenset({"the", "a", "an", "to", "of", "for", "my", "your", "this", "that", "button", "btn", "icon"})


def _missing(q: QueryIndex, e: ElementText) -> float:
    """Share of the query's content words the element does not carry.

    A word counts as carried when the element's name, hint or resource id has it, starts with it, contains it once spaces are
    dropped, or differs from it by one slip, or when it is part of a phrase naming a concept the element shares ("log in" for
    "Sign in"). An input asked for by its label, and an element with no words of its own (found through a label), score 0: the
    query names the label, not the element.
    """
    if q.query.field or not q.content or (not e.norm and e.hint is None):
        return 0.0
    explained: set[str] = set()
    for phrase, concept in q.phrases:
        if concept in e.concepts:
            explained.update(tn.tokens_of_normalized(phrase))
    miss = sum(1 for t in q.content if t not in explained and not _carried(t, e))
    return miss / len(q.content)


def _in_squashed(t: str, e: ElementText) -> bool:
    """t appears in the squashed name or hint starting where a word starts ("wifi" in "Wi-Fi", not "cast" in "Podcasts")."""
    i = e.squashed.find(t)
    while i >= 0:
        if i in e.word_starts:
            return True
        i = e.squashed.find(t, i + 1)
    return False


# Prefixes that turn a word into its opposite: un-install, dis-connect, de-select, non-stop.
_NEGATING = ("un", "dis", "de", "non")


def _carried(t: str, e: ElementText) -> bool:
    if t in e.words:
        return True
    # "Uninstall" holds "install" but means the opposite: a word inside its own negation is not carried
    if any(p + t in e.words for p in _NEGATING):
        return False
    if len(t) >= 3 and _in_squashed(t, e):
        return True
    for u in e.words:
        if len(t) >= 3 and len(u) >= 3 and (u.startswith(t) or t.startswith(u)):
            return True
        if len(t) >= 4 and len(u) >= 4 and tn.one_slip(t, u):
            return True
    return False
