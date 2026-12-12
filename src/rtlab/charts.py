"""Static charts for the README and write-up (matplotlib, PNG).

- staircase.png: TTFO p50 and p95 for each configuration, with every run's
  p95 as a small dot so run-to-run spread is visible, and the 500 ms target.
- stages.png: median time per stage for each configuration, stacked, so you
  can see which stage each optimization shrank.

Only reads summary.json files from real runs; refuses synthetic ones.
"""

from __future__ import annotations

import json
from pathlib import Path

# Reference categorical palette (light mode), fixed order.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"

STAGE_ORDER = [
    ("stt", "speech-to-text"),
    ("llm_ttft", "LLM first token"),
    ("first_phrase", "LLM first phrase"),
    ("tts_ttfa", "TTS first audio"),
    ("video_ttff", "first video frame"),
]
TARGET_MS = 500


def _load(folder: str) -> tuple[str, dict]:
    s = json.loads((Path(folder) / "summary.json").read_text(encoding="utf-8"))
    if (s.get("meta") or {}).get("synthetic"):
        raise ValueError(f"{folder} is a SYNTHETIC dry run; charts only use real runs")
    label = (s.get("meta") or {}).get("config") or Path(folder).name
    if s.get("conversation_mode"):
        label += " conv"
    return label, s


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _fmt_ms(v: float) -> str:
    return f"{v / 1000:.1f} s" if v >= 1000 else f"{v:.0f} ms"


def make_charts(folders: list[str], out: str, title: str = "laptop", command: str = "") -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    data = [_load(f) for f in folders]
    labels = [d[0] for d in data]
    outdir = Path(out)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    foot = "Source: " + ", ".join(str(Path(f) / "summary.json") for f in folders)

    # ---------------------------------------------------------- staircase
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150, facecolor=SURFACE)
    xs = list(range(len(data)))
    p50 = [d[1]["ttfo_ms"]["p50"] for d in data]
    p95 = [d[1]["ttfo_ms"]["p95"] for d in data]
    for x, (_, s) in zip(xs, data):
        runs = [r["ttfo_p95_ms"] for r in s["per_run"].values()]
        ax.scatter([x + 0.08] * len(runs), runs, s=10, color=SERIES[1], alpha=0.45, linewidths=0, zorder=3)
    ax.plot(xs, p95, color=SERIES[1], linewidth=2, marker="o", markersize=7, markeredgecolor=SURFACE, markeredgewidth=2, zorder=4, label="p95 TTFO (dots: each run's p95)")
    ax.plot(xs, p50, color=SERIES[0], linewidth=2, marker="o", markersize=7, markeredgecolor=SURFACE, markeredgewidth=2, zorder=4, label="p50 TTFO")
    for x, a, b in zip(xs, p50, p95):
        ax.annotate(_fmt_ms(a), (x, a), textcoords="offset points", xytext=(0, -16), ha="center", fontsize=8, color=TEXT)
        ax.annotate(_fmt_ms(b), (x, b), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8, color=TEXT)
    ax.axhline(TARGET_MS, color=TEXT2, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate("target 500 ms", (xs[-1], TARGET_MS), textcoords="offset points", xytext=(0, 4), ha="right", fontsize=8, color=TEXT2)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _fmt_ms(v)))
    ax.set_xticks(xs, labels)
    ax.set_xlim(-0.5, len(xs) - 0.5)
    ax.set_ylim(min(min(p50), TARGET_MS) * 0.6, max(max(p95), *[max(r["ttfo_p95_ms"] for r in d[1]["per_run"].values()) for d in data]) * 1.4)
    _style(ax)
    ax.set_title(f"Time to first output by step ({title})", loc="left", fontsize=12, color=TEXT)
    ax.legend(loc="upper right", frameon=False, fontsize=8, labelcolor=TEXT)
    fig.text(0.01, 0.01, foot, fontsize=6, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    p = outdir / "staircase.png"
    fig.savefig(p, facecolor=SURFACE)
    plt.close(fig)
    paths.append(p)

    # ------------------------------------------------------------- stages
    present = [k for k, _ in STAGE_ORDER if any(k in d[1]["stages_ms"] for d in data)]
    fig, ax = plt.subplots(figsize=(8, 1.8 + 0.55 * len(data)), dpi=150, facecolor=SURFACE)
    ys = list(range(len(data)))[::-1]
    left = [0.0] * len(data)
    for si, key in enumerate(present):
        vals = [d[1]["stages_ms"].get(key, {}).get("p50", 0.0) for d in data]
        name = dict(STAGE_ORDER)[key]
        ax.barh(ys, vals, left=left, height=0.55, color=SERIES[si], edgecolor=SURFACE, linewidth=2, label=name, zorder=3)
        left = [a + b for a, b in zip(left, vals)]
    for y, total, (_, s) in zip(ys, left, data):
        ax.annotate(f"TTFO p50 {_fmt_ms(s['ttfo_ms']['p50'])}", (total, y), textcoords="offset points", xytext=(6, -3), fontsize=8, color=TEXT)
    ax.set_yticks(ys, labels)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _fmt_ms(v)))
    ax.set_xlim(0, max(left) * 1.25)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_title(f"Median time per stage ({title})", loc="left", fontsize=12, color=TEXT)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.12 - 0.3 / len(data)), ncol=len(present), frameon=False, fontsize=8, labelcolor=TEXT)
    fig.text(0.01, 0.01, "Stage medians don't add up exactly to the TTFO median. " + foot, fontsize=6, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    p = outdir / "stages.png"
    fig.savefig(p, facecolor=SURFACE)
    plt.close(fig)
    paths.append(p)
    return paths
