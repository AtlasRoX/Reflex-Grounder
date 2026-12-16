"""Text normalization and similarity. Matches the Eidas Kotlin implementation exactly, so features agree across both."""
from __future__ import annotations

import unicodedata

ID_NOISE = frozenset({
    "id", "btn", "button", "tv", "txt", "text", "textview", "iv", "img", "image", "imageview", "view", "layout",
    "ll", "rl", "fl", "cl", "container", "item", "icon", "ic", "lbl", "label", "et", "edit", "edittext", "root", "content",
    "wrapper", "holder", "main", "android",
})


def _letter_or_digit(c: str) -> bool:
    cat = unicodedata.category(c)
    return cat[0] == "L" or cat == "Nd"


def normalize(s: str) -> str:
    """NFKC, lower case, every run of non-letter/non-digit characters folded to one space."""
    if not s:
        return s
    out = []
    space = True
    for c in unicodedata.normalize("NFKC", s).lower():
        if _letter_or_digit(c):
            out.append(c)
            space = False
        elif not space:
            out.append(" ")
            space = True
    return "".join(out).rstrip()


def tokens_of_normalized(n: str) -> list[str]:
    return n.split(" ") if n else []


def tokens(s: str) -> list[str]:
    return tokens_of_normalized(normalize(s))


def id_tokens(resource_id: str | None) -> list[str]:
    """Meaningful words of a resource id: `com.app:id/btnSendMessage` gives [send, message]."""
    if not resource_id or not resource_id.strip():
        return []
    tail = resource_id.split(":id/", 1)[1] if ":id/" in resource_id else resource_id
    tail = tail.rsplit("/", 1)[-1]
    out: list[str] = []
    word: list[str] = []

    def flush() -> None:
        if word:
            w = "".join(word).lower()
            if len(w) > 1 and w not in ID_NOISE:
                out.append(w)
            word.clear()

    for i, c in enumerate(tail):
        if not unicodedata.category(c).startswith("L"):
            flush()
        elif c.isupper() and i > 0 and tail[i - 1].islower():
            flush()
            word.append(c)
        else:
            word.append(c)
    flush()
    return out


def _grams(s: str) -> set[str]:
    return {s} if len(s) < 3 else {s[i:i + 3] for i in range(len(s) - 2)}


def trigram_dice(a: str, b: str) -> float:
    x, y = a.replace(" ", ""), b.replace(" ", "")
    if not x or not y:
        return 0.0
    if x == y:
        return 1.0
    ga, gb = _grams(x), _grams(y)
    return 2.0 * len(ga & gb) / (len(ga) + len(gb))


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    common = len(a & b)
    return common / (len(a) + len(b) - common)


def one_slip(a: str, b: str) -> bool:
    """At most one slip between a and b: a swapped pair of neighbours, or one letter dropped, added or changed."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    i = 0
    while i < la and i < lb and a[i] == b[i]:
        i += 1
    if la == lb:
        if a[i + 1:] == b[i + 1:]:
            return True
        return i + 1 < la and a[i] == b[i + 1] and a[i + 1] == b[i] and a[i + 2:] == b[i + 2:]
    return a[i + 1:] == b[i:] if la > lb else a[i:] == b[i + 1:]


def recall(query: set[str], have: set[str]) -> float:
    if not query:
        return 0.0
    return sum(1 for t in query if t in have) / len(query)
