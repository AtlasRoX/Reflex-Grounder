"""Turns a step instruction ("Click on the Sign out option at the top") into the short query a planner would pass to a grounder.

Instructions that name a target only by position ("the first result", "anywhere on the screen") have no words a grounder can match;
they are reported as positional and left out of grounding data.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..features import Query

_QUOTED = re.compile(r"[\"“”']([^\"“”']{2,60})[\"“”']")
_LEAD_CLAUSE = re.compile(r"^(?:(?:at|on|in|from) (?:the )?(?:top|bottom|left|right|middle|center|centre|upper|lower)[^,]*,\s*)", re.I)
_VERB = re.compile(
    r"^(?:please\s+)?(?:now\s+)?(?:click|tap|press|select|choose|hit|touch|open|go|navigate|switch|toggle|check(?!\s*box)|uncheck(?!\s*box)|enable|disable|turn on|turn off)"
    r"(?:\s+(?:on|onto|to|into|in|at))?\s+", re.I)
_ARTICLE = re.compile(r"^(?:the|a|an|on|to|in)\s+", re.I)
_TAIL = re.compile(
    r"\s+(?:at|on|in|from|under|below|above|near|beside|next to|located|present|presented|displayed|shown|which|that|to|for|of the screen|"
    r"in the|on the)\b.*$", re.I)
_WIDGET = re.compile(r"\s+(?:button|icon|option|options|tab|link|text|label|card|symbol|menu item|item|field|box|bar|toggle|switch|check ?box|"
                     r"radio button|dropdown|drop down|image|logo|folder|section|page|area)s?$", re.I)
_ROLE_WORDS = [(re.compile(r"\b(?:check ?box|checkbox)\b", re.I), "checkbox"), (re.compile(r"\b(?:switch|toggle)\b", re.I), "switch")]
_POSITIONAL = re.compile(r"^(?:the\s+)?(?:first|second|third|fourth|fifth|last|top|bottom|\d+(?:st|nd|rd|th))\b|^anywhere\b|^(?:it|this|that|here|there)$", re.I)
_SEARCH = re.compile(r"^search\s+(?:bar|box|field|icon|button|option)$", re.I)
_OWNED = re.compile(r"^(?:check ?box|checkbox|switch|toggle|button|icon|option|radio button)\s+(?:of|for|next to|beside|near)\s+(?:the\s+)?(.+)$", re.I)
_PREVIOUS = re.compile(r"^(?:previous|last)\s+(?:page|screen)$", re.I)
# names people give icons that carry another name on screen
_ALIASES = {"three dots": "more options", "3 dots": "more options", "three dot": "more options", "kebab": "more options",
            "hamburger": "menu", "hamburger menu": "menu", "menu bar": "menu", "cross": "close", "x": "close", "cross mark": "close"}


@dataclass(frozen=True)
class Extracted:
    query: Query | None
    reason: str = ""


def extract(instruction: str) -> Extracted:
    s = " ".join(instruction.strip().split())
    if not s:
        return Extracted(None, "empty")
    role = next((r for rx, r in _ROLE_WORDS if rx.search(s)), None)
    quoted = _QUOTED.search(s)
    if quoted and not re.search(r"\b(?:type|enter|input|write)\b", s, re.I):
        return Extracted(Query(quoted.group(1).strip(), role=role))
    s = s.rstrip(" .!")
    s = _LEAD_CLAUSE.sub("", s)
    for _ in range(2):
        if _OWNED.match(s):
            break  # "switch next to Wi-Fi": here "switch" is the control, not a verb
        stripped = _VERB.sub("", s)
        if stripped != s and not _WIDGET.sub("", " " + _TAIL.sub("", stripped)).strip():
            break  # "select button": the verb is the name of the control
        s = _ARTICLE.sub("", stripped)
    if re.match(r"^(?:back|home)\b", s, re.I) and len(s.split()) <= 3 and "button" not in s.lower():
        return Extracted(None, "navigation")
    owned = _OWNED.match(s)
    if owned:
        s = owned.group(1)
    if _PREVIOUS.match(_TAIL.sub("", s)):
        return Extracted(None, "navigation")
    s = _TAIL.sub("", s)
    s = _ARTICLE.sub("", s)
    if _SEARCH.match(s):
        s = "search"
    for _ in range(2):
        s = _WIDGET.sub("", s)
    s = s.strip(" ,.;:-")
    s = _ALIASES.get(s.lower(), s)
    if not s:
        return Extracted(None, "no words")
    if _POSITIONAL.search(s):
        return Extracted(None, "positional")
    if len(s.split()) > 8:
        return Extracted(None, "too long")
    return Extracted(Query(s, role=role))
