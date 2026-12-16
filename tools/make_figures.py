"""Renders the README banner, diagrams and plots into docs/images/.

    python tools/make_figures.py

Reads benchmarks/results.json, benchmarks/curves.json (from tools/curves.py) and model/grounder.json. Needs matplotlib and numpy.
"""
from __future__ import annotations

import json
import os
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "docs", "images")

# palette: validated categorical slots 1-3, text inks, recessive grid
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
RED = "#ec4647"
INK, INK2, INK3 = "#191919", "#666666", "#9c9c9c"
GRID, SURFACE, PANEL = "#e6e6e6", "#ffffff", "#f5f7fa"
NAVY, NAVY2 = "#0b1726", "#13243a"
MODELS = [("v0.1", "v0.1 (released)", BLUE), ("synthetic-only", "synthetic-only", ORANGE), ("prior", "prior (no training)", AQUA)]
DPI = 200

_fonts = {f.name for f in font_manager.fontManager.ttflist}
SANS = "Segoe UI" if "Segoe UI" in _fonts else "DejaVu Sans"
MONO = "Consolas" if "Consolas" in _fonts else "DejaVu Sans Mono"
plt.rcParams.update({
    "font.family": SANS, "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": GRID,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "figure.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})


def load(path: str) -> dict:
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        return json.load(f)


def save(fig, name: str) -> None:
    fig.savefig(os.path.join(OUT, name), dpi=DPI)
    plt.close(fig)
    print("wrote", os.path.join("docs", "images", name))


def heading(fig, title: str, subtitle: str) -> None:
    h = fig.get_figheight()
    fig.text(0.04, 1 - 0.22 / h, title, fontsize=15, weight="bold", color=INK, va="top")
    fig.text(0.04, 1 - 0.58 / h, subtitle, fontsize=10, color=INK2, va="top")


def plot_top(fig, extra: float = 0.0) -> float:
    """Top of the plot area: below the heading, and below a legend row when [extra] makes room for one (inches)."""
    return 1 - (1.05 + extra) / fig.get_figheight()


def box(ax, x, y, w, h, title, lines=(), fill=PANEL, edge=GRID, title_color=INK, line_color=INK2, size=11, r=0.06):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", facecolor=fill, edgecolor=edge, linewidth=1.2))
    step, gap = size + 4.5, 7
    total = size + (gap + step * len(lines) if lines else 0)
    top = total / 2
    centre = (x + w / 2, y + h / 2)
    ax.annotate(title, centre, xytext=(0, top), textcoords="offset points", ha="center", va="top", fontsize=size, weight="bold",
                color=title_color)
    for i, line in enumerate(lines):
        ax.annotate(line, centre, xytext=(0, top - size - gap - i * step), textcoords="offset points", ha="center", va="top",
                    fontsize=size - 1.5, color=line_color)


def arrow(ax, a, b, color=INK3, rad=0.0, lw=1.6, zorder=1):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, color=color, linewidth=lw,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2, zorder=zorder))


# ---------------------------------------------------------------- banner

def banner() -> None:
    fig = plt.figure(figsize=(12, 3.6), facecolor=NAVY)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    # faint grid of dots, like a layout canvas
    xs, ys = np.meshgrid(np.arange(0.2, 12, 0.3), np.arange(0.2, 3.6, 0.3))
    ax.scatter(xs, ys, s=0.6, color="#1d3350", zorder=0)

    ax.text(0.65, 2.55, "Reflex Grounder", fontsize=34, weight="bold", color="white", va="center")
    ax.text(0.68, 1.88, "Find the element a phrase means on any Android screen.", fontsize=14, color="#c9d6e8", va="center")
    ax.text(0.68, 1.48, "Local, calibrated, about 2 ms per screen. No LLM, no GPU.", fontsize=14, color="#c9d6e8", va="center")
    x = 0.68
    for chip in ("26 features", "2 KB model", "pure Python", "Apache 2.0"):
        w = 0.13 * len(chip) * 0.72 + 0.36
        ax.add_patch(FancyBboxPatch((x, 0.62), w, 0.38, boxstyle="round,pad=0,rounding_size=0.19", facecolor=NAVY2,
                                    edgecolor="#2d4a70", linewidth=1))
        ax.text(x + w / 2, 0.81, chip, ha="center", va="center", fontsize=10.5, color="#dce6f3")
        x += w + 0.16

    # phone with a dialog: the query picks Save, not the sentence that mentions saving, not Discard
    px, py, pw, ph = 8.55, 0.28, 1.9, 3.04
    ax.add_patch(FancyBboxPatch((px, py), pw, ph, boxstyle="round,pad=0,rounding_size=0.22", facecolor="#eef2f7",
                                edgecolor="#3a5a85", linewidth=2.2, zorder=2))
    ax.add_patch(FancyBboxPatch((px + 0.75, py + ph - 0.13), 0.4, 0.05, boxstyle="round,pad=0,rounding_size=0.025",
                                facecolor="#3a5a85", edgecolor="none", zorder=3))
    for i, w in enumerate((1.3, 1.0, 1.4, 0.9)):  # dimmed list behind the dialog
        ax.add_patch(FancyBboxPatch((px + 0.18, py + 2.45 - i * 0.32), w, 0.12, boxstyle="round,pad=0,rounding_size=0.05",
                                    facecolor="#cfd8e3", edgecolor="none", zorder=3))
    dx, dy, dw, dh = px + 0.12, py + 0.75, pw - 0.24, 1.2
    ax.add_patch(FancyBboxPatch((dx, dy), dw, dh, boxstyle="round,pad=0,rounding_size=0.08", facecolor="white",
                                edgecolor="#c5cfdb", linewidth=1, zorder=4))
    ax.text(dx + 0.12, dy + dh - 0.2, "Save changes?", fontsize=9.5, weight="bold", color=INK, zorder=5, va="center")
    ax.text(dx + 0.12, dy + dh - 0.45, "Your edits will be lost", fontsize=7.5, color=INK2, zorder=5, va="center")
    ax.text(dx + 0.12, dy + dh - 0.63, "if you leave now.", fontsize=7.5, color=INK2, zorder=5, va="center")
    # candidate boxes with their probabilities
    ax.add_patch(FancyBboxPatch((dx + 0.08, dy + dh - 0.75), dw - 0.16, 0.66, boxstyle="round,pad=0,rounding_size=0.04",
                                facecolor="none", edgecolor=INK3, linewidth=0.9, linestyle=(0, (2, 2)), zorder=6))
    ax.text(dx + dw - 0.12, dy + dh - 0.06, "0.00", fontsize=6.5, color=INK2, ha="right", va="bottom", zorder=6, family=MONO)
    bw = 0.7
    ax.add_patch(FancyBboxPatch((dx + 0.1, dy + 0.1), bw, 0.3, boxstyle="round,pad=0,rounding_size=0.06", facecolor="#eef2f7",
                                edgecolor=INK3, linewidth=0.9, linestyle=(0, (2, 2)), zorder=6))
    ax.text(dx + 0.1 + bw / 2, dy + 0.25, "Discard", fontsize=8, color=INK, ha="center", va="center", zorder=7)
    ax.text(dx + 0.1 + bw / 2, dy + 0.02, "0.00", fontsize=6.5, color=INK2, ha="center", va="top", zorder=7, family=MONO)
    sx = dx + dw - 0.1 - bw
    ax.add_patch(FancyBboxPatch((sx, dy + 0.1), bw, 0.3, boxstyle="round,pad=0,rounding_size=0.06", facecolor=BLUE,
                                edgecolor="none", zorder=6))
    ax.text(sx + bw / 2, dy + 0.25, "Save", fontsize=8, color="white", weight="bold", ha="center", va="center", zorder=7)
    ax.add_patch(FancyBboxPatch((sx - 0.05, dy + 0.05), bw + 0.1, 0.4, boxstyle="round,pad=0,rounding_size=0.08",
                                facecolor="none", edgecolor="#7fb6f2", linewidth=2.2, zorder=8))
    # the query and its answer
    ax.add_patch(FancyBboxPatch((6.3, 2.35), 1.55, 0.52, boxstyle="round,pad=0,rounding_size=0.26", facecolor=NAVY2,
                                edgecolor="#2d4a70", linewidth=1, zorder=3))
    ax.text(6.47, 2.61, "query", fontsize=8.5, color="#8aa3c2", va="center", zorder=4)
    ax.text(7.03, 2.61, '"save"', fontsize=12, color="white", va="center", family=MONO, zorder=4)
    arrow(ax, (7.85, 2.5), (sx + bw / 2 + 0.05, dy + 0.5), color="#7fb6f2", rad=-0.25, lw=2)
    arrow(ax, (sx + bw + 0.08, dy + 0.25), (10.58, dy + 0.18), color="#7fb6f2", lw=1.6, zorder=9)
    ax.text(10.65, dy + 0.25, "Save", fontsize=11, color="white", weight="bold", va="center")
    ax.text(10.65, dy - 0.05, "p = 1.00, acted", fontsize=9, color="#9fc6f3", va="center", family=MONO)
    ax.text(10.65, 2.2, "Not the sentence", fontsize=9, color="#8aa3c2", va="center")
    ax.text(10.65, 1.95, "about saving,", fontsize=9, color="#8aa3c2", va="center")
    ax.text(10.65, 1.7, "not Discard.", fontsize=9, color="#8aa3c2", va="center")
    fig.savefig(os.path.join(OUT, "banner.png"), dpi=DPI, facecolor=NAVY)
    plt.close(fig)
    print("wrote docs/images/banner.png")


# ---------------------------------------------------------------- diagrams

def how_it_works() -> None:
    fig = plt.figure(figsize=(12, 4.6))
    heading(fig, "How it works", "One pass per screen. Every step is plain arithmetic on the accessibility tree.")
    ax = fig.add_axes((0.02, 0.02, 0.96, plot_top(fig) - 0.02))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3.1)
    ax.axis("off")
    box(ax, 0.1, 1.75, 2.0, 1.15, "Query", ['"switch" near "Wi-Fi"', "text, role, field, near"])
    box(ax, 0.1, 0.25, 2.0, 1.15, "Screen", ["accessibility tree:", "role, name, bounds, id"])
    box(ax, 2.75, 0.85, 2.0, 1.5, "Screen index", ["merge a row with its own", "title; captions name", "unlabelled fields; list", "rows own their buttons"])
    box(ax, 5.4, 0.85, 2.0, 1.5, "26 features", ["text match, typos", "meaning (concepts)", "role, layout, near", "penalties"])
    box(ax, 8.05, 0.85, 1.7, 1.5, "Score", ["logit = b + w · x", "softmax over all", 'candidates + "none"'], fill="#eaf2fc",
        edge="#b8d3f3")
    box(ax, 10.3, 1.75, 1.6, 1.15, "Act", ["p ≥ 0.83:", "tap or type"], fill="#e6f7f2", edge="#a6e3d2")
    box(ax, 10.3, 0.25, 1.6, 1.15, "Ask planner", ["unsure, or the", "target is absent"], fill="#fdf0e9", edge="#f6c9b0")
    arrow(ax, (2.1, 2.3), (2.75, 1.85))
    arrow(ax, (2.1, 0.85), (2.75, 1.35))
    arrow(ax, (4.75, 1.6), (5.4, 1.6))
    arrow(ax, (7.4, 1.6), (8.05, 1.6))
    arrow(ax, (9.75, 1.85), (10.3, 2.3))
    arrow(ax, (9.75, 1.35), (10.3, 0.85))
    ax.text(6.0, 0.35, "about 2 ms per screen in pure Python  ·  the model is 27 numbers  ·  Kotlin and Python compute identical features",
            ha="center", fontsize=9, color=INK2)
    save(fig, "how-it-works.png")


def data_pipeline() -> None:
    fig = plt.figure(figsize=(12, 5.0))
    heading(fig, "Data and training", "Real human demonstrations plus exact synthetic labels. Whole apps are held out for validation.")
    ax = fig.add_axes((0.02, 0.02, 0.96, plot_top(fig) - 0.02))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3.4)
    ax.axis("off")
    # lane 1: AndroidControl
    box(ax, 0.1, 1.95, 2.1, 1.25, "AndroidControl", ["15,283 episodes, 833 apps", "50 GB in 20 shards"])
    box(ax, 2.65, 1.95, 2.1, 1.25, "Stream converter", ["screenshots dropped", "element tables: 80 MB"])
    box(ax, 5.2, 1.95, 2.3, 1.25, "Instruction → query", ['"Click on the Save', 'button"  →  save'])
    # lane 2: synthetic
    box(ax, 0.1, 0.2, 2.1, 1.25, "Synthetic generator", ["15 screen kinds", "thousands of app styles"])
    box(ax, 2.65, 0.2, 2.1, 1.25, "Cases", ["exact, prefix, typo, synonym,", "role, icon, near, field, absent"])
    box(ax, 5.2, 0.2, 2.3, 1.25, "Samples", ["56,087 synthetic", "30,170 real (train split)"])
    box(ax, 7.95, 1.0, 1.8, 1.45, "Trainer", ["Adam, listwise loss", "safety bounds", "threshold on held-", "out apps"], fill="#eaf2fc",
        edge="#b8d3f3")
    box(ax, 10.2, 1.95, 1.7, 1.25, "Model", ["grounder.json", "under 2 KB"], fill="#e6f7f2", edge="#a6e3d2")
    box(ax, 10.2, 0.2, 1.7, 1.25, "Benchmark", ["AndroidControl test", "+ 15,000 synthetic"])
    arrow(ax, (2.2, 2.57), (2.65, 2.57))
    arrow(ax, (4.75, 2.57), (5.2, 2.57))
    arrow(ax, (6.35, 1.95), (6.35, 1.45))
    arrow(ax, (2.2, 0.82), (2.65, 0.82))
    arrow(ax, (4.75, 0.82), (5.2, 0.82))
    arrow(ax, (7.5, 0.95), (7.95, 1.45))
    arrow(ax, (9.75, 2.0), (10.2, 2.4))
    arrow(ax, (11.05, 1.95), (11.05, 1.45))
    save(fig, "data-pipeline.png")


# ---------------------------------------------------------------- plots

def results_bars(results: dict) -> None:
    metrics = [("synthetic (unseen apps)", "coverage", "Synthetic\ncoverage"), ("androidcontrol test", "top1", "Real screens\ntop-1"),
               ("androidcontrol test", "coverage", "Real screens\ncoverage"), ("androidcontrol test", "precision", "Real screens\nprecision")]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    fig.subplots_adjust(top=plot_top(fig, 0.4), bottom=0.14, left=0.07, right=0.98)
    heading(fig, "Results on data never used in training",
            "Share of cases. Real screens: 4,436 AndroidControl test steps. Synthetic: 15,000 cases from unseen apps.")
    x = np.arange(len(metrics))
    width = 0.24
    for i, (key, label, color) in enumerate(MODELS):
        vals = [results[key]["groups"][g]["all"][m] for g, m, _ in metrics]
        bars = ax.bar(x + (i - 1) * width, vals, width, color=color, edgecolor=SURFACE, linewidth=1.5, label=label, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_xticks(x, [m[2] for m in metrics], fontsize=10, color=INK)
    ax.set_ylim(0, 1.05)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.01), ncol=3, fontsize=9.5)
    fig.text(0.07, 0.025, "Real-screen precision is a lower bound: a tap on a card's title counts as wrong when the human tapped its picture.",
             fontsize=8.5, color=INK2)
    save(fig, "results.png")


def tradeoff(curves: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.0))
    fig.subplots_adjust(top=plot_top(fig, 0.3), bottom=0.13, left=0.07, right=0.98, wspace=0.22)
    heading(fig, "Coverage against precision as the threshold moves",
            "Each line sweeps the acceptance threshold from 0.50 to 0.99. Dots mark the threshold each model ships with.")
    for ax, data, title in ((axes[0], "androidcontrol", "Real screens (AndroidControl test)"), (axes[1], "synthetic", "Synthetic (unseen apps)")):
        for key, label, color in MODELS:
            pts = [p for p in curves["thresholds"][key][data] if p["precision"] is not None]
            ax.plot([p["coverage"] for p in pts], [p["precision"] for p in pts], color=color, linewidth=2, label=label, zorder=3)
            ship = next(p for p in pts if abs(p["threshold"] - curves["thresholds"][key]["shipped"]) < 1e-9)
            ax.scatter([ship["coverage"]], [ship["precision"]], s=46, color=color, edgecolor=SURFACE, linewidth=2, zorder=4)
            if key == "v0.1":
                below = data == "androidcontrol"  # on the real panel the other lines run just above the dot
                ax.annotate(f"v0.1 ships at {ship['threshold']:.2f}", (ship["coverage"], ship["precision"]),
                            xytext=(44, -40) if below else (-14, 14), textcoords="offset points", fontsize=9, color=INK,
                            ha="left" if below else "right",
                            arrowprops={"arrowstyle": "-", "color": INK3, "linewidth": 0.8, "shrinkA": 0, "shrinkB": 4})
        ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=8)
        ax.set_xlabel("coverage (acted, and right)")
        ax.set_ylabel("precision (right, of actions)")
    axes[0].set_xlim(0.4, 0.72)
    axes[0].set_ylim(0.9, 1.0)
    axes[1].set_xlim(0.45, 0.92)
    axes[1].set_ylim(0.988, 1.0006)
    axes[0].legend(loc="lower left", fontsize=9)
    save(fig, "tradeoff.png")


def kinds(results: dict) -> None:
    order = ["exact", "prefix", "field", "near", "typo", "synonym", "icon", "role"]
    names = {"exact": "exact name", "prefix": "start of name", "field": "input field", "near": "next to a label", "typo": "typo",
             "synonym": "synonym", "icon": "icon by id", "role": "role + label"}
    fig, ax = plt.subplots(figsize=(10, 5.6))
    fig.subplots_adjust(top=plot_top(fig, 0.4), bottom=0.1, left=0.17, right=0.97)
    heading(fig, "Synthetic coverage by kind of query",
            "Share of cases where the model acts on the right element. Precision is at least 0.99 in every row.")
    y = np.arange(len(order))[::-1]
    h = 0.25
    for i, (key, label, color) in enumerate(MODELS):
        vals = [results[key]["groups"]["synthetic (unseen apps)"][k]["coverage"] for k in order]
        ax.barh(y + (1 - i) * h, vals, h, color=color, edgecolor=SURFACE, linewidth=1.2, label=label, zorder=3)
    ax.set_yticks(y, [names[k] for k in order], fontsize=10, color=INK)
    ax.set_xlim(0, 1.0)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("coverage")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.18, 1.01), ncol=3, fontsize=9.5)
    save(fig, "kinds.png")


def weights(model: dict) -> None:
    bounded = {"concept_conflict", "disabled", "offscreen", "role_mismatch", "field_miss", "exact", "focused", "passive_text"}
    pairs = sorted(zip(model["features"], model["weights"]), key=lambda p: p[1])
    fig, ax = plt.subplots(figsize=(10, 7.6))
    fig.subplots_adjust(top=plot_top(fig, 0.1), bottom=0.08, left=0.2, right=0.95)
    heading(fig, "What the released model learned", "Weight per feature; features range from 0 to 1. Bold names are held by safety "
            "bounds that training cannot cross.")
    y = np.arange(len(pairs))
    vals = [w for _, w in pairs]
    ax.barh(y, vals, 0.62, color=[BLUE if v >= 0 else RED for v in vals], edgecolor=SURFACE, linewidth=1, zorder=3)
    ax.set_yticks(y, [n for n, _ in pairs], fontsize=9.5, family=MONO)
    for t, (n, _) in zip(ax.get_yticklabels(), pairs):
        t.set_color(INK)
        if n in bounded:
            t.set_fontweight("bold")
    for yi, v in zip(y, vals):
        ax.text(v + (-0.12 if v < 0 else 0.12), float(yi), f"{v:+.2f}" if v else "0.00", va="center", ha="right" if v < 0 else "left",
                fontsize=8, color=INK2)
    ax.axvline(0, color=INK3, linewidth=1)
    ax.set_xlim(min(vals) - 1.2, max(vals) + 1.2)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(f"weight  (bias {model['bias']:+.2f}; the \"none\" option has logit 0)")
    save(fig, "weights.png")


def latency(curves: dict) -> None:
    pts = np.array(curves["latency"])
    n, ms = pts[:, 0], pts[:, 1]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    fig.subplots_adjust(top=plot_top(fig, 0.1), bottom=0.13, left=0.08, right=0.97)
    med, p95 = statistics.median(ms), float(np.percentile(ms, 95))
    heading(fig, "Grounding time per screen",
            f"Pure Python, one CPU core, including indexing the screen. 4,436 real screens: median {med:.1f} ms, 95th percentile {p95:.1f} ms.")
    ax.scatter(n, ms, s=9, color=BLUE, alpha=0.35, edgecolor="none", zorder=3)
    edges = np.arange(0, n.max() + 10, 10)
    mids, meds = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = ms[(n >= lo) & (n < hi)]
        if len(sel) >= 15:
            mids.append((lo + hi) / 2)
            meds.append(float(np.median(sel)))
    ax.plot(mids, meds, color=INK, linewidth=2, zorder=4)
    ax.annotate("median", (mids[-1], meds[-1]), xytext=(6, 0), textcoords="offset points", fontsize=9, color=INK, va="center")
    ax.set_xlabel("candidate elements on the screen")
    ax.set_ylabel("milliseconds")
    ax.set_ylim(0, float(np.percentile(ms, 99.5)) * 1.1)
    ax.set_xlim(0, n.max() + 8)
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
