"""Element tables from android_env AndroidAccessibilityForest protos, read the way an on-device screen reader reports them.

Rules (kept in step with the Eidas app's screen reader so features computed here match the ones a phone computes):
- windows of the input method, accessibility overlay, magnification and split-screen divider types are skipped; the rest are read
  top layer first;
- a node is reported when it is visible, at least 5 px in both directions after clipping to the screen, and has a label of its own
  (text, then content description, then hint) or is interactive (clickable, long-clickable, editable, scrollable);
- a clickable node without its own label is named by its descendants' labels (up to 60 characters);
- the resource id is kept only for unnamed or editable elements, and only when it reads like a word;
- bounds are on a 0-999 scale in both directions.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .wire import fields, packed_varints, signed32

MIN_SIZE = 5
MAX_DEPTH = 80
AGGREGATE_MAX = 60
SKIPPED_WINDOW_TYPES = {2, 4, 5, 6}
ACTION_SET_TEXT = 2097152


@dataclass
class Node:
    uid: int = 0
    rect: tuple[int, int, int, int] = (0, 0, 0, 0)
    class_name: str = ""
    desc: str = ""
    hint: str = ""
    package: str = ""
    text: str = ""
    rid: str = ""
    checked: bool = False
    clickable: bool = False
    editable: bool = False
    enabled: bool = False
    focused: bool = False
    long_clickable: bool = False
    password: bool = False
    scrollable: bool = False
    selected: bool = False
    visible: bool = False
    actions: list[int] = field(default_factory=list)
    children: list[int] = field(default_factory=list)


def _rect(buf: bytes) -> tuple[int, int, int, int]:
    r = [0, 0, 0, 0]
    for num, _, v in fields(buf):
        if 1 <= num <= 4:
            r[num - 1] = signed32(v)
    return r[0], r[1], r[2], r[3]


_BOOLS = {13: "checked", 14: "clickable", 15: "editable", 16: "enabled", 18: "focused", 19: "long_clickable",
          20: "password", 21: "scrollable", 22: "selected", 23: "visible"}
_STRINGS = {3: "class_name", 4: "desc", 5: "hint", 6: "package", 7: "text", 10: "rid"}


def _node(buf: bytes) -> Node:
    n = Node()
    for num, wt, v in fields(buf):
        if num == 1:
            n.uid = signed32(v)
        elif num == 2:
            n.rect = _rect(v)
        elif num in _STRINGS:
            setattr(n, _STRINGS[num], v.decode("utf-8", "replace"))
        elif num in _BOOLS:
            setattr(n, _BOOLS[num], bool(v))
        elif num == 24:
            for anum, _, av in fields(v):
                if anum == 1:
                    n.actions.append(signed32(av))
        elif num == 25:
            n.children.extend(signed32(c) for c in (packed_varints(v) if wt == 2 else [v]))
    return n


@dataclass
class Window:
    type: int
    layer: int
    nodes: dict[int, Node]


def forest(buf: bytes) -> list[Window]:
    out = []
    for num, _, wbuf in fields(buf):
        if num != 1:
            continue
        wtype, layer, nodes = 0, 0, {}
        for wnum, _, wv in fields(wbuf):
            if wnum == 4:
                layer = signed32(wv)
            elif wnum == 6:
                wtype = wv
            elif wnum == 11:
                for tnum, _, nb in fields(wv):
                    if tnum == 1:
                        node = _node(nb)
                        nodes[node.uid] = node
        out.append(Window(wtype, layer, nodes))
    return out


def _own_label(n: Node) -> str | None:
    for s in (n.text, n.desc, n.hint):
        s = s.strip()
        if s:
            return s
    return None


def _showing_hint(n: Node) -> bool:
    hint = n.hint.strip()
    if not hint:
        return False
    text = n.text.strip()
    return not n.desc.strip() if not text else text == hint


_ID_WORD = re.compile(r"^[A-Za-z0-9_]{4,}$")
_ID_LETTERS = re.compile(r"[A-Za-z]{3}")


def _readable_rid(rid: str) -> str | None:
    if not rid:
        return None
    short = rid.rsplit("/", 1)[-1]
    return short if _ID_WORD.match(short) and _ID_LETTERS.search(short) else None


def _norm(p: int, size: int) -> int:
    if size <= 1:
        return 0
    return min(999, max(0, round(p * 999.0 / (size - 1))))


def _take_whole(s: str, mx: int) -> str:
    if len(s) <= mx:
        return s
    cut = s.rfind(" ", 0, mx + 1)
    return s[:cut if cut > 0 else mx]


def elements(windows: list[Window], width: int, height: int) -> list[dict]:
    """The element table for one screen. Each element also carries its pixel rectangle under "px" (for locating tap points)."""
    out: list[dict] = []
    seen: set[str] = set()
    content = sorted((w for w in windows if w.type not in SKIPPED_WINDOW_TYPES), key=lambda w: -w.layer)

    def descendant_label(w: Window, n: Node) -> str:
        parts: list[str] = []

        def walk(c: Node, depth: int) -> None:
            if depth > 6 or len(" ".join(parts)) > AGGREGATE_MAX:
                return
            for cid in c.children:
                child = w.nodes.get(cid)
                if child is None or not child.visible:
                    continue
                own = _own_label(child)
                if own is not None and own not in parts:
                    parts.append(own)
                walk(child, depth + 1)

        walk(n, 0)
        joined = " ".join(parts)
        return _take_whole(joined, AGGREGATE_MAX) + "…" if len(joined) > AGGREGATE_MAX else joined

    def visit(w: Window, n: Node, depth: int, guard: set[int]) -> None:
        if depth > MAX_DEPTH or n.uid in guard:
            return
        guard.add(n.uid)
        if n.visible:
            editable = n.editable or ACTION_SET_TEXT in n.actions
            own = (n.hint.strip() or None) if n.password else _own_label(n)
            l, t, r, b = n.rect
            l, t, r, b = max(0, l), max(0, t), min(width, r), min(height, b)
            if r <= l or b <= t:
                l = t = r = b = 0
            usable = (r - l) >= MIN_SIZE and (b - t) >= MIN_SIZE
            interactive = n.clickable or n.long_clickable or editable or n.scrollable
            if usable and (own is not None or interactive):
                label = own if own is not None else (descendant_label(w, n) if n.clickable else "")
                role = n.class_name.rsplit(".", 1)[-1] or "View"
                key = f"{role}|{label}|{l},{t},{r},{b}"
                if key not in seen:
                    seen.add(key)
                    states = [s for s, on in (("checked", n.checked), ("selected", n.selected), ("disabled", not n.enabled)) if on]
                    out.append({
                        "role": role, "name": label,
                        "bounds": [_norm(l, width), _norm(t, height), _norm(r, width), _norm(b, height)],
                        "resourceId": _readable_rid(n.rid) if (not label or editable) else None,
                        "clickable": n.clickable, "editable": editable, "scrollable": n.scrollable,
                        "longClickable": n.long_clickable, "hint": own is not None and _showing_hint(n),
                        "focused": n.focused, "secret": n.password,
                        "placeholder": (n.hint.strip() or None) if editable else None,
                        "searchField": editable and "search" in n.class_name.lower(),
                        "states": states, "px": [l, t, r, b], "package": n.package,
                    })
        for cid in n.children:
            child = w.nodes.get(cid)
            if child is not None:
                visit(w, child, depth + 1, guard)

    for w in content:
        if not w.nodes:
            continue
        child_ids = {c for n in w.nodes.values() for c in n.children}
        roots = [n for uid, n in w.nodes.items() if uid not in child_ids] or [w.nodes[min(w.nodes)]]
        guard: set[int] = set()
        for root in roots:
            visit(w, root, 0, guard)
    return out
