"""What a control means, independent of wording: "OK", "Okay" and "Confirm" are all CONFIRM.

Matching rules (on normalized text):
- a phrase matches on whole-word boundaries ("ok" does not match "book");
- the longest matching phrase wins over phrases it contains, so "don't allow" is DENY, not also ALLOW;
- a phrase right after a negation the table does not know ("dn't allow", "never send") names nothing.
"""
from __future__ import annotations

import re

from .text import normalize

TABLE: dict[str, list[str]] = {
    "confirm": ["ok", "okay", "confirm", "yes"],
    "cancel": ["cancel"],
    "back": ["back", "navigate up", "go back"],
    "close": ["close", "dismiss", "no thanks", "no thank you"],
    "next": ["next", "continue", "proceed"],
    "done": ["done", "finish", "finished"],
    "allow": ["allow", "while using the app"],
    "allow_once": ["only this time", "allow once"],
    "allow_always": ["allow all the time", "always allow"],
    "deny": ["deny", "don t allow", "dont allow", "do not allow"],
    "skip": ["skip"],
    "later": ["later", "not now", "maybe later", "remind me later", "ask me later"],
    "got_it": ["got it", "ok got it", "i understand", "understood"],
    "search": ["search", "find"],
    "send": ["send"],
    "settings": ["settings", "setting", "preferences"],
    "save": ["save"],
    "discard": ["discard", "don t save", "dont save", "do not save"],
    "delete": ["delete", "remove"],
    "share": ["share"],
    "more": ["more", "more options"],
    "home": ["home"],
    "profile": ["me", "profile", "account", "my account"],
    "login": ["log in", "login", "sign in", "signin"],
    "logout": ["log out", "logout", "sign out", "signout"],
    "signup": ["sign up", "signup", "register", "create account"],
    "add": ["add", "new", "create"],
    "edit": ["edit"],
    "message": ["message", "messages", "chat"],
    "call": ["call", "dial"],
    "pay": ["pay", "pay now", "checkout", "check out", "place order", "buy now", "submit order"],
    "accept": ["accept", "accept all", "agree", "i agree", "agree and continue"],
    "reject": ["reject", "reject all", "decline", "necessary only", "only necessary", "essential only"],
    "update": ["update", "update now", "upgrade"],
    "rate": ["rate", "rate us", "rate now"],
    "install": ["install"],
    "retry": ["retry", "try again"],
    "wait": ["wait"],
    "open": ["open"],
    "play": ["play"],
    "shuffle": ["shuffle", "shuffle play"],
    "voice": ["voice", "voice search", "voice input", "mic", "microphone"],
    # phone makers word the same page differently ("About phone" on one, "About device" on another)
    "about_device": ["about phone", "about device", "about tablet", "about this phone", "phone info", "device info"],
    # starting a new conversation or mail; longer than the "new" of add, so "new chat" is this and not "add"
    "compose": ["compose", "start chat", "new chat", "new conversation", "start conversation", "write email", "compose email", "new email"],
    # calculator keys, named in words by accessibility ("Equals", "Multiply") and by planners ("times", "equal")
    "equals": ["equals", "equal", "equal to"],
    "multiply": ["multiply", "multiplied by", "times", "multiplication"],
    "divide": ["divide", "divided by", "division"],
    "capture": ["shutter", "take photo", "take picture", "take a photo", "take a picture", "capture"],
}

_PAIRS = [
    ("confirm", "cancel"), ("allow", "deny"), ("allow_once", "deny"), ("allow_always", "deny"), ("accept", "reject"), ("next", "back"),
    ("save", "delete"), ("login", "signup"), ("login", "logout"), ("save", "discard"), ("update", "later"), ("install", "cancel"),
    ("pay", "cancel"), ("send", "delete"), ("allow_once", "allow_always"),
]
OPPOSITES = frozenset(_PAIRS + [(b, a) for a, b in _PAIRS])

# longest first (stable for equal lengths, in table order), so shorter phrases inside a matched span are skipped
_PHRASES = sorted(((normalize(w), c) for c, words in TABLE.items() for w in words), key=lambda p: -len(p[0]))

NEGATION_WORDS = frozenset({"not", "no", "never", "nt", "don", "dont", "dnt", "cant", "wont", "didnt", "doesnt", "isnt", "shouldnt"})
NEGATION_FRAGMENT = re.compile(r"t+|d[aeiou]?n+[a-z]?t*")
NOT_NEGATION = frozenset({"done", "dine", "dune", "dane", "dene", "den", "din", "dan", "dun"})


def _negated(padded: str, start: int, taken: list[bool]) -> bool:
    before = start - 1
    if before < 0 or padded[before] != " ":
        return False
    end = before
    while end > 0 and padded[end - 1] == " ":
        end -= 1
    frm = end
    while frm > 0 and padded[frm - 1] != " ":
        frm -= 1
    if frm == end or any(taken[frm:end]):
        return False
    word = padded[frm:end]
    return word in NEGATION_WORDS or (NEGATION_FRAGMENT.fullmatch(word) is not None and word not in NOT_NEGATION)


def concepts_of(normalized: str) -> set[str]:
    return {c for _, c in phrases_of(normalized)}


def phrases_of(normalized: str) -> list[tuple[str, str]]:
    """The phrases of normalized text that name a concept, each with that concept, in table order; negated phrases are left out."""
    if not normalized:
        return []
    padded = f" {normalized} "
    taken = [False] * len(padded)
    out: list[tuple[str, str]] = []
    for text, concept in _PHRASES:
        needle = f" {text} "
        frm = 0
        while True:
            at = padded.find(needle, frm)
            if at < 0:
                break
            start = at + 1
            end = start + len(text)
            if not any(taken[start:end]):
                for i in range(start, end):
                    taken[i] = True
                if not _negated(padded, start, taken):
                    out.append((text, concept))
            frm = at + 1
    return out


def opposed(a: set[str], b: set[str]) -> bool:
    return any((x, y) in OPPOSITES for x in a for y in b)
