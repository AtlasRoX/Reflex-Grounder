"""Renders the README banner, diagrams and plots into docs/images/.

    python tools/make_figures.py

Reads benchmarks/results.json, benchmarks/curves.json (from tools/curves.py) and model/grounder.json. Needs matplotlib and numpy.

Typeface: Google Sans (text), Google Sans 17pt (display sizes) and Google Sans Code (code), when installed. Without them the
figures fall back to DejaVu Sans and DejaVu Sans Mono, so they still render anywhere.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import os
import statistics
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reflex_grounder.trainer import DEFAULT_BOUNDS  # noqa: E402

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from matplotlib.ticker import FormatStrFormatter, MultipleLocator  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "docs", "images")
DPI = 240
WIDTH = 10.0  # inches; every figure shares it, so text has the same size in the README

# ---------------------------------------------------------------- palette
# categorical slots 1-3 of the validated default palette (they pass all-pairs CVD checks), text inks, recessive grid
BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
INK, INK2, INK3 = "#191919", "#5f6368", "#9aa0a6"
GRID, RULE, SURFACE = "#eceff3", "#d5dae1", "#ffffff"
CARD, CARD_EDGE = "#f8f9fb", "#dfe3e8"
NAVY, NAVY2, NAVY_EDGE, NAVY_TEXT, NAVY_MUTED, GLOW = "#0b1726", "#13243a", "#2d4a70", "#dce6f3", "#8aa3c2", "#7fb6f2"
MODELS = [("v0.3", "v0.3 (released)", BLUE), ("v0.2", "v0.2", ORANGE), ("prior", "prior (no training)", AQUA)]
RELEASED = MODELS[0][0]
_MODEL = json.loads(Path("model/grounder.json").read_text(encoding="utf-8"))
N_FEATURES = len(_MODEL["features"])
THRESHOLD = _MODEL["minConfidence"]

# ---------------------------------------------------------------- type


def _register_fonts() -> tuple[str, str, str]:
    dirs = [os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\Windows\Fonts"), r"C:\Windows\Fonts", os.path.expanduser("~/.fonts"),
            os.path.expanduser("~/.local/share/fonts"), os.path.expanduser("~/Library/Fonts"), "/usr/share/fonts", "/Library/Fonts"]
    for d in dirs:
        for f in glob.glob(os.path.join(d, "**", "GoogleSans*.ttf"), recursive=True):
            font_manager.fontManager.addfont(f)
    names = {f.name for f in font_manager.fontManager.ttflist}
    text = "Google Sans" if "Google Sans" in names else "DejaVu Sans"
    display = "Google Sans 17pt" if "Google Sans 17pt" in names else text
    mono = "Google Sans Code" if "Google Sans Code" in names else "DejaVu Sans Mono"
    if text == "DejaVu Sans":
        print("Google Sans is not installed: falling back to DejaVu Sans", file=sys.stderr)
    return text, display, mono


SANS, DISPLAY, MONO = _register_fonts()
FALLBACK = [SANS, "DejaVu Sans"]  # per-glyph fallback for symbols the typeface lacks

# one type scale, in points
T_TITLE, T_SUB, T_BODY, T_SMALL, T_NOTE = 19, 12, 12, 11, 10.5

plt.rcParams.update({
    "font.family": FALLBACK, "font.size": T_BODY, "text.color": INK,
    "axes.labelcolor": INK2, "axes.labelsize": T_SMALL, "axes.labelpad": 8, "axes.edgecolor": RULE, "axes.linewidth": 1.0,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "axes.titlesize": T_BODY,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": T_SMALL, "ytick.labelsize": T_SMALL, "xtick.major.size": 0,
    "ytick.major.size": 0, "xtick.major.pad": 7, "ytick.major.pad": 7,
    "grid.color": GRID, "grid.linewidth": 1.0, "legend.frameon": False, "legend.fontsize": T_SMALL, "legend.handlelength": 1.4,
    "legend.handleheight": 0.9, "legend.columnspacing": 1.8, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
})

# ---------------------------------------------------------------- layout helpers
LEFT_IN = 0.5  # heading and plots start at the same inset


def load(path: str) -> dict:
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        return json.load(f)


def save(fig, name: str, facecolor: str = SURFACE) -> None:
    fig.savefig(os.path.join(OUT, name), dpi=DPI, facecolor=facecolor)
    plt.close(fig)
    print("wrote", f"docs/images/{name}")


def heading(fig, title: str, subtitle: str) -> float:
    """Title and subtitle at the top left; returns the inches they take, for the plot area below."""
    h, w = fig.get_figheight(), fig.get_figwidth()
    fig.text(LEFT_IN / w, 1 - 0.3 / h, title, fontsize=T_TITLE, family=[DISPLAY, "DejaVu Sans"], weight="semibold", color=INK, va="top")
    fig.text(LEFT_IN / w, 1 - 0.72 / h, subtitle, fontsize=T_SUB, color=INK2, va="top")
    return 1.05


def area(fig, top_in: float, bottom_in: float = 0.75, left_in: float = 0.95, right_in: float = 0.35, **kw) -> None:
    h, w = fig.get_figheight(), fig.get_figwidth()
    fig.subplots_adjust(top=1 - top_in / h, bottom=bottom_in / h, left=left_in / w, right=1 - right_in / w, **kw)


def legend_row(fig, top_in: float, handles: list[tuple[str, str]], kind: str = "box") -> None:
    """A legend as one row of swatches under the heading, aligned with the heading."""
    h, w = fig.get_figheight(), fig.get_figwidth()
    x = LEFT_IN
    y = 1 - top_in / h
    for label, color in handles:
        if kind == "box":
            fig.patches.append(FancyBboxPatch((x / w, y - 0.055 / h), 0.2 / w, 0.13 / h, boxstyle="round,pad=0,rounding_size=0.004",
                                              transform=fig.transFigure, facecolor=color, edgecolor="none"))
        else:
            fig.lines.append(Line2D([x / w, (x + 0.26) / w], [y + 0.01 / h, y + 0.01 / h], transform=fig.transFigure, color=color,
                                        linewidth=2.6, solid_capstyle="round"))
        t = fig.text((x + 0.32) / w, y, label, fontsize=T_SMALL, color=INK, va="center")
        fig.canvas.draw()
        x += 0.32 + t.get_window_extent().width / fig.dpi + 0.4


def footnote(fig, text: str) -> None:
    fig.text(LEFT_IN / fig.get_figwidth(), 0.22 / fig.get_figheight(), text, fontsize=T_NOTE, color=INK2, va="bottom")


def card(ax, x, y, w, h, title, lines=(), accent=INK3, fill=CARD, edge=CARD_EDGE, size=10.5):
    """A diagram box: rounded card, a coloured accent bar on its left, a bold title and lines, centred."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.07", facecolor=fill, edgecolor=edge, linewidth=1.1,
                                zorder=2))
    ax.add_patch(FancyBboxPatch((x + 0.02, y + 0.14), 0.05, h - 0.28, boxstyle="round,pad=0,rounding_size=0.025", facecolor=accent,
                                edgecolor="none", zorder=3))
    step, gap = size + 5.5, 7
    total = size + (gap + step * len(lines) if lines else 0)
    centre = (x + w / 2 + 0.03, y + h / 2)
    ax.annotate(title, centre, xytext=(0, total / 2), textcoords="offset points", ha="center", va="top", fontsize=size + 0.5,
                weight="semibold", color=INK, zorder=4)
    for i, line in enumerate(lines):
        ax.annotate(line, centre, xytext=(0, total / 2 - size - gap - i * step), textcoords="offset points", ha="center", va="top",
                    fontsize=size - 1, color=INK2, zorder=4)


def arrow(ax, a, b, color=INK3, rad=0.0, lw=1.6, zorder=1, head=12):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=head, color=color, linewidth=lw,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=3, shrinkB=3, zorder=zorder, capstyle="round"))


def diagram_axes(fig, top_in: float):
    h = fig.get_figheight()
    ax = fig.add_axes((0.0, 0.0, 1.0, 1 - top_in / h))
    ax.set_xlim(0, fig.get_figwidth())
    ax.set_ylim(0, h - top_in)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax


# ---------------------------------------------------------------- banner

def banner() -> None:
    w, h = WIDTH, 3.0
    fig = plt.figure(figsize=(w, h), facecolor=NAVY)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.axis("off")
    xs, ys = np.meshgrid(np.arange(0.15, w, 0.25), np.arange(0.15, h, 0.25))
    ax.scatter(xs, ys, s=0.5, color="#1b3049", zorder=0, linewidths=0)

    ax.text(0.5, 2.12, "Reflex Grounder", fontsize=34, family=[DISPLAY, "DejaVu Sans"], weight="bold", color="white", va="center")
    ax.text(0.53, 1.56, "Find the element a phrase means on any Android screen.", fontsize=13.5, color="#c9d6e8", va="center")
    ax.text(0.53, 1.23, "Local and calibrated. About 2 ms per screen, no LLM, no GPU.", fontsize=13.5, color="#c9d6e8", va="center")
    x = 0.53
    for chip in (f"{N_FEATURES} features", "2 KB model", "pure Python", "Apache 2.0"):
        t = ax.text(0, 0, chip, fontsize=11)
        fig.canvas.draw()
        tw = t.get_window_extent().width / fig.dpi
        t.remove()
        cw = tw + 0.36
        ax.add_patch(FancyBboxPatch((x, 0.5), cw, 0.36, boxstyle="round,pad=0,rounding_size=0.18", facecolor=NAVY2, edgecolor=NAVY_EDGE,
                                    linewidth=1))
        ax.text(x + cw / 2, 0.68, chip, ha="center", va="center", fontsize=11, color=NAVY_TEXT)
        x += cw + 0.14

    # a phone with a dialog: the query picks Save, not the sentence about saving, not Discard
    px, py, pw, ph = 6.85, 0.25, 1.55, 2.5
    ax.add_patch(FancyBboxPatch((px, py), pw, ph, boxstyle="round,pad=0,rounding_size=0.2", facecolor="#eef2f7", edgecolor="#3a5a85",
                                linewidth=2.2, zorder=2))
    ax.add_patch(FancyBboxPatch((px + pw / 2 - 0.17, py + ph - 0.12), 0.34, 0.045, boxstyle="round,pad=0,rounding_size=0.022",
                                facecolor="#3a5a85", edgecolor="none", zorder=3))
    for i, bw_ in enumerate((1.05, 0.8)):
        ax.add_patch(FancyBboxPatch((px + 0.16, py + 2.03 - i * 0.26), bw_, 0.1, boxstyle="round,pad=0,rounding_size=0.05",
                                    facecolor="#d3dbe5", edgecolor="none", zorder=3))
    dx, dy, dw, dh = px + 0.1, py + 0.55, pw - 0.2, 1.0
    ax.add_patch(FancyBboxPatch((dx, dy), dw, dh, boxstyle="round,pad=0,rounding_size=0.07", facecolor="white", edgecolor="#c5cfdb",
                                linewidth=1, zorder=4))
    ax.text(dx + 0.1, dy + dh - 0.17, "Save changes?", fontsize=9, weight="semibold", color=INK, zorder=5, va="center")
    ax.text(dx + 0.1, dy + dh - 0.37, "Your edits will be lost", fontsize=7, color=INK2, zorder=5, va="center")
    ax.text(dx + 0.1, dy + dh - 0.52, "if you leave now.", fontsize=7, color=INK2, zorder=5, va="center")
    ax.add_patch(FancyBboxPatch((dx + 0.06, dy + dh - 0.62), dw - 0.12, 0.55, boxstyle="round,pad=0,rounding_size=0.035",
                                facecolor="none", edgecolor=INK3, linewidth=0.8, linestyle=(0, (2, 2)), zorder=6))
    bw, bh = 0.58, 0.25
    ax.add_patch(FancyBboxPatch((dx + 0.07, dy + 0.08), bw, bh, boxstyle="round,pad=0,rounding_size=0.05", facecolor="#eef2f7",
                                edgecolor=INK3, linewidth=0.8, linestyle=(0, (2, 2)), zorder=6))
    ax.text(dx + 0.07 + bw / 2, dy + 0.08 + bh / 2, "Discard", fontsize=7.5, color=INK, ha="center", va="center", zorder=7)
    sx = dx + dw - 0.07 - bw
    ax.add_patch(FancyBboxPatch((sx, dy + 0.08), bw, bh, boxstyle="round,pad=0,rounding_size=0.05", facecolor=BLUE, edgecolor="none",
                                zorder=6))
    ax.text(sx + bw / 2, dy + 0.08 + bh / 2, "Save", fontsize=7.5, color="white", weight="semibold", ha="center", va="center", zorder=7)
    ax.add_patch(FancyBboxPatch((sx - 0.045, dy + 0.035), bw + 0.09, bh + 0.09, boxstyle="round,pad=0,rounding_size=0.08",
                                facecolor="none", edgecolor=GLOW, linewidth=2, zorder=8))
    # probabilities beside the candidates
    ax.text(dx + dw - 0.08, dy + dh - 0.04, "p 0.00", fontsize=6.5, color=INK2, ha="right", va="bottom", zorder=7, family=MONO)
    ax.text(dx + 0.07 + bw / 2, dy + 0.02, "p 0.00", fontsize=6.5, color=INK2, ha="center", va="top", zorder=7, family=MONO)

    # the query, and what came out
    qx, qy = 5.05, 2.05
    ax.add_patch(FancyBboxPatch((qx, qy), 1.5, 0.44, boxstyle="round,pad=0,rounding_size=0.22", facecolor=NAVY2, edgecolor=NAVY_EDGE,
                                linewidth=1, zorder=3))
    ax.text(qx + 0.17, qy + 0.22, "query", fontsize=9, color=NAVY_MUTED, va="center", zorder=4)
    ax.text(qx + 0.72, qy + 0.22, '"save"', fontsize=12, color="white", va="center", family=MONO, zorder=4)
    arrow(ax, (qx + 1.5, qy + 0.22), (px - 0.02, qy + 0.05), color=GLOW, rad=-0.15, lw=1.8, zorder=9, head=11)
    rx = px + pw + 0.32
    arrow(ax, (sx + bw + 0.06, dy + 0.2), (rx - 0.05, dy + 0.2), color=GLOW, lw=1.6, zorder=9, head=10)
    ax.text(rx, dy + 0.27, "Save", fontsize=12, color="white", weight="semibold", va="center")
    ax.text(rx, dy + 0.02, "p = 1.00, acted", fontsize=9, color="#9fc6f3", va="center", family=MONO)
    ax.text(rx, 1.95, "Not the sentence", fontsize=9.5, color=NAVY_MUTED, va="center")
    ax.text(rx, 1.75, "about saving,", fontsize=9.5, color=NAVY_MUTED, va="center")
    ax.text(rx, 1.55, "not Discard.", fontsize=9.5, color=NAVY_MUTED, va="center")
    save(fig, "banner.png", facecolor=NAVY)


# ---------------------------------------------------------------- diagrams

def how_it_works() -> None:
    fig = plt.figure(figsize=(WIDTH, 4.05))
    top = heading(fig, "How it works", "One pass per screen. Every step is plain arithmetic on the accessibility tree.")
    ax = diagram_axes(fig, top)
    cw, ch, ch2, sw = 1.7, 1.08, 1.72, 1.25
    ymid = 1.72
    y_top, y_bot = ymid + 0.08, ymid - 0.08 - ch
    xs = [0.45, 2.45, 4.5, 6.55, 8.3]
    card(ax, xs[0], y_top, cw, ch, "Query", ['"switch" near "Wi-Fi"', "text, role, field, near"], accent=INK3)
    card(ax, xs[0], y_bot, cw, ch, "Screen", ["accessibility tree:", "role, name, bounds, id"], accent=INK3)
    card(ax, xs[1], ymid - ch2 / 2, cw, ch2, "Screen index", ["a row and its title", "are one target;", "captions name fields;",
                                                             "list rows own buttons"], accent=BLUE)
    card(ax, xs[2], ymid - ch2 / 2, cw, ch2, f"{N_FEATURES} features", ["text match, typos", "meaning (concepts)", "role, layout, near",
                                                            "penalties"], accent=BLUE)
    card(ax, xs[3], ymid - ch2 / 2, sw, ch2, "Score", ["b + w · x", "softmax over", 'all + "none"'], accent=BLUE)
    card(ax, xs[4], y_top, sw, ch, "Act", [f"p ≥ {THRESHOLD:.2f}:", "tap or type"], accent=AQUA)
    card(ax, xs[4], y_bot, sw, ch, "Ask planner", ["not sure, or", "target absent"], accent=ORANGE)
    arrow(ax, (xs[0] + cw, y_top + ch / 2), (xs[1], ymid + 0.35))
    arrow(ax, (xs[0] + cw, y_bot + ch / 2), (xs[1], ymid - 0.35))
    arrow(ax, (xs[1] + cw, ymid), (xs[2], ymid))
    arrow(ax, (xs[2] + cw, ymid), (xs[3], ymid))
    arrow(ax, (xs[3] + sw, ymid + 0.3), (xs[4], y_top + ch / 2))
    arrow(ax, (xs[3] + sw, ymid - 0.3), (xs[4], y_bot + ch / 2))
    ax.text(WIDTH / 2, 0.1, f"About 2 ms per screen in pure Python.   The model is {N_FEATURES + 1} numbers.   Kotlin and Python compute identical features.",
            ha="center", fontsize=T_NOTE, color=INK2)
    save(fig, "how-it-works.png")


def data_pipeline() -> None:
    fig = plt.figure(figsize=(WIDTH, 4.25))
    top = heading(fig, "Data and training", "Real human demonstrations plus exact synthetic labels. Whole apps are held out for validation.")
    ax = diagram_axes(fig, top)
    cw, ch = 1.62, 1.08
    y1, y2 = 1.82, 0.22
    xs = [0.45, 2.37, 4.29]
    card(ax, xs[0], y1, cw, ch, "AndroidControl", ["15,283 episodes", "833 apps, 50 GB"], accent=INK3)
    card(ax, xs[1], y1, cw, ch, "Stream converter", ["drops screenshots,", "keeps 80 MB of trees"], accent=BLUE)
    card(ax, xs[2], y1, cw, ch, "Query extraction", ['"Click on the Save', 'button"  →  save'], accent=BLUE)
    card(ax, xs[0], y2, cw, ch, "Synthetic screens", ["31 screen kinds,", "thousands of styles"], accent=INK3)
    card(ax, xs[1], y2, cw, ch, "Cases", ["exact, typo, synonym,", "role, icon, absent"], accent=BLUE)
    card(ax, xs[2], y2, cw, ch, "Samples", ["117,182 synthetic", "30,176 real (train)"], accent=BLUE)
    tx, tw, th = 6.38, 1.4, 1.6
    ty = (y2 + y1 + ch) / 2 - th / 2
    card(ax, tx, ty, tw, th, "Trainer", ["listwise loss", "safety bounds", "held-out apps"], accent=BLUE)
    mx = 8.2
    card(ax, mx, y1, 1.35, ch, "Model", ["grounder.json", "under 2 KB"], accent=AQUA)
    card(ax, mx, y2, 1.35, ch, "Benchmark", ["4,436 real steps", "14,999 synthetic"], accent=ORANGE)
    arrow(ax, (xs[0] + cw, y1 + ch / 2), (xs[1], y1 + ch / 2))
    arrow(ax, (xs[1] + cw, y1 + ch / 2), (xs[2], y1 + ch / 2))
    arrow(ax, (xs[2] + cw / 2, y1), (xs[2] + cw / 2, y2 + ch))
    arrow(ax, (xs[0] + cw, y2 + ch / 2), (xs[1], y2 + ch / 2))
    arrow(ax, (xs[1] + cw, y2 + ch / 2), (xs[2], y2 + ch / 2))
    arrow(ax, (xs[2] + cw, y2 + ch / 2), (tx, ty + 0.45))
    arrow(ax, (tx + tw, ty + th - 0.45), (mx, y1 + ch / 2))
    arrow(ax, (mx + 0.675, y1), (mx + 0.675, y2 + ch))
    save(fig, "data-pipeline.png")


# ---------------------------------------------------------------- plots

def results_bars(results: dict) -> None:
    metrics = [("synthetic (unseen apps)", "coverage", "Synthetic\ncoverage"), ("androidcontrol test", "top1", "Real screens\ntop-1"),
               ("androidcontrol test", "coverage", "Real screens\ncoverage"), ("androidcontrol test", "precision", "Real screens\nprecision")]
    fig, ax = plt.subplots(figsize=(WIDTH, 5.4))
    top = heading(fig, "Results on data never used in training",
                  "Share of cases. Real: 4,436 AndroidControl test steps. Synthetic: 14,999 cases from unseen apps.")
    legend_row(fig, top + 0.2, [(label, color) for _, label, color in MODELS])
    area(fig, top + 0.6, bottom_in=1.05, left_in=0.95)
    x = np.arange(len(metrics))
    width = 0.25
    for i, (key, _, color) in enumerate(MODELS):
        vals = [results[key]["groups"][g]["all"][m] for g, m, _ in metrics]
        bars = ax.bar(x + (i - 1) * width, vals, width, color=color, edgecolor=SURFACE, linewidth=2, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=T_NOTE - 0.5, color=INK2)
    ax.set_xticks(x, [m[2] for m in metrics], fontsize=T_SMALL, color=INK)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.grid(axis="x", visible=False)
    ax.spines["left"].set_visible(False)
    footnote(fig, "Real-screen precision is a lower bound: a tap on a card's title counts as wrong when the human tapped its picture.")
    save(fig, "results.png")


def tradeoff(curves: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 5.2))
    top = heading(fig, "Coverage against precision as the threshold moves",
                  "Each line sweeps the acceptance threshold from 0.50 to 0.99. Dots mark the threshold each model ships with.")
    legend_row(fig, top + 0.2, [(label, color) for _, label, color in MODELS], kind="line")
    area(fig, top + 0.95, bottom_in=0.8, left_in=0.95, right_in=0.3, wspace=0.3)
    panels = ((axes[0], "androidcontrol", "Real screens (AndroidControl test)", (0.4, 0.68), (0.9, 0.98), 0.02, "%.2f"),
              (axes[1], "synthetic", "Synthetic (unseen apps)", (0.45, 0.92), (0.989, 1.0005), 0.002, "%.3f"))
    for ax, data, title, xl, yl, ystep, yfmt in panels:
        for key, _, color in MODELS[::-1]:
            pts = [p for p in curves["thresholds"][key][data] if p["precision"] is not None]
            ax.plot([p["coverage"] for p in pts], [p["precision"] for p in pts], color=color, linewidth=2.4, zorder=3)
            ship = next(p for p in pts if abs(p["threshold"] - curves["thresholds"][key]["shipped"]) < 1e-9)
            ax.scatter([ship["coverage"]], [ship["precision"]], s=70, color=color, edgecolor=SURFACE, linewidth=2.2, zorder=5)
            if key == RELEASED:
                below = data == "androidcontrol"
                ax.annotate(f"{RELEASED} ships at {ship['threshold']:.2f}", (ship["coverage"], ship["precision"]),
                            xytext=(40, 38) if below else (-30, -70), textcoords="offset points", fontsize=T_NOTE, color=INK,
                            ha="center" if below else "right", va="center",
                            arrowprops={"arrowstyle": "-", "color": INK3, "linewidth": 1, "shrinkA": 2, "shrinkB": 6})
        ax.set_title(title, loc="left", fontsize=T_BODY, color=INK, pad=12, weight="semibold")
        ax.set_xlim(*xl)
        ax.set_ylim(*yl)
        ax.yaxis.set_major_locator(MultipleLocator(ystep))
        ax.yaxis.set_major_formatter(FormatStrFormatter(yfmt))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f" if data == "androidcontrol" else "%.1f"))
        ax.set_xlabel("coverage")
        ax.set_ylabel("precision")
    save(fig, "tradeoff.png")


def kinds(results: dict) -> None:
    order = ["exact", "prefix", "field", "near", "typo", "synonym", "icon", "role"]
    names = {"exact": "exact name", "prefix": "start of a name", "field": "input field", "near": "next to a label", "typo": "typo",
             "synonym": "synonym", "icon": "icon by its id", "role": "role and label"}
    fig, ax = plt.subplots(figsize=(WIDTH, 6.4))
    top = heading(fig, "Synthetic coverage by kind of query",
                  "Share of cases where the model acts on the right element. Precision is at least 0.99 in every row.")
    legend_row(fig, top + 0.2, [(label, color) for _, label, color in MODELS])
    area(fig, top + 0.6, bottom_in=0.75, left_in=1.75)
    y = np.arange(len(order))[::-1]
    hgt = 0.26
    for i, (key, _, color) in enumerate(MODELS):
        vals = [results[key]["groups"]["synthetic (unseen apps)"][k]["coverage"] for k in order]
        ax.barh(y + (1 - i) * hgt, vals, hgt, color=color, edgecolor=SURFACE, linewidth=1.6, zorder=3)
        if key == RELEASED:
            for yi, v in zip(y, vals):
                ax.text(v + 0.012, float(yi) + hgt, f"{v:.2f}", va="center", fontsize=T_NOTE - 0.5, color=INK2)
    ax.set_yticks(y, [names[k] for k in order], fontsize=T_SMALL, color=INK)
    ax.set_xlim(0, 1.06)
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("coverage")
    save(fig, "kinds.png")


def weights(model: dict) -> None:
    bounded = set(DEFAULT_BOUNDS)  # the trainer's safety bounds, so the figure cannot drift from them
    pairs = sorted(zip(model["features"], model["weights"]), key=lambda p: p[1])
    fig, ax = plt.subplots(figsize=(WIDTH, 8.2))
    top = heading(fig, "What the released model learned",
                  "Weight per feature (each feature is between 0 and 1). Names in bold have safety bounds training cannot cross.")
    area(fig, top + 0.3, bottom_in=0.85, left_in=2.05, right_in=0.5)
    y = np.arange(len(pairs))
    vals = [w for _, w in pairs]
    ax.barh(y, vals, 0.64, color=[BLUE if v > 0 else RED for v in vals], edgecolor=SURFACE, linewidth=1, zorder=3)
    ax.set_yticks(y, [n for n, _ in pairs], fontsize=T_SMALL)
    for t, (n, _) in zip(ax.get_yticklabels(), pairs):
        t.set_color(INK if n in bounded else INK2)
        if n in bounded:
            t.set_fontweight("bold")
    for yi, v in zip(y, vals):
        ax.text(v + (-0.1 if v < 0 else 0.1), float(yi), f"{v:+.2f}" if v else "0", va="center", ha="right" if v < 0 else "left",
                fontsize=T_NOTE - 0.5, color=INK2)
    ax.axvline(0, color=INK3, linewidth=1.2, zorder=4)
    ax.set_xlim(min(vals) - 1.6, max(vals) + 1.0)
    ax.set_ylim(-0.7, len(pairs) - 0.3)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(f'weight   (bias {model["bias"]:+.2f}; the "none" option has logit 0)')
    save(fig, "weights.png")


def latency(curves: dict) -> None:
    pts = np.array(curves["latency"])
    n, ms = pts[:, 0], pts[:, 1]
    med, p95 = statistics.median(ms), float(np.percentile(ms, 95))
    fig, ax = plt.subplots(figsize=(WIDTH, 5.3))
    top = heading(fig, "Grounding time per screen",
                  f"Pure Python on one CPU core, indexing included. 4,436 real screens: median {med:.1f} ms, 95th percentile {p95:.1f} ms.")
    area(fig, top + 0.3, bottom_in=1.05, left_in=0.95)
    ax.scatter(n, ms, s=12, color=BLUE, alpha=0.28, edgecolor="none", zorder=3)
    edges = np.arange(0, n.max() + 10, 10)
    mids, meds = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = ms[(n >= lo) & (n < hi)]
        if len(sel) >= 15:
            mids.append((lo + hi) / 2)
            meds.append(float(np.median(sel)))
    ax.plot(mids, meds, color=INK, linewidth=2.4, zorder=4)
    ax.annotate("median", (mids[-1], meds[-1]), xytext=(8, 0), textcoords="offset points", fontsize=T_NOTE, color=INK, va="center")
    ax.set_xlabel("candidate elements on the screen")
    ax.set_ylabel("milliseconds")
    ylim = 12.6
    ax.set_ylim(0, ylim)
    ax.set_yticks(range(0, 13, 2))
    ax.set_xlim(0, 190)
    ax.yaxis.set_major_locator(MultipleLocator(2))
    ax.xaxis.set_major_locator(MultipleLocator(25))
    over = ms[ms > ylim]
    if len(over):
        footnote(fig, f"{len(over)} screens slower than {ylim:g} ms are off the top of the chart; the slowest took {over.max():.1f} ms.")
    save(fig, "latency.png")


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    results = load("benchmarks/results.json")
    curves = load("benchmarks/curves.json")
    model = load("model/grounder.json")
    banner()
    how_it_works()
    data_pipeline()
    results_bars(results)
    tradeoff(curves)
    kinds(results)
    weights(model)
    latency(curves)


if __name__ == "__main__":
    main()
