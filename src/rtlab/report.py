"""Text reports: stage table and an ASCII latency waterfall.

The web viewer and PNG charts come in later milestones; this is the version
that works in any terminal and in CI logs.
"""

from __future__ import annotations

from . import tracing as tr
from .stats import percentile

LABELS = {
    tr.VAD_END: "end of user speech",
    tr.STT_FINAL: "STT final transcript",
    tr.LLM_FIRST_TOKEN: "LLM first token",
    tr.LLM_FIRST_PHRASE: "first phrase ready",
    tr.TTS_FIRST_AUDIO: "TTS first audio chunk",
    tr.VIDEO_FIRST_FRAME: "first video frame",
    tr.FIRST_OUTPUT: "first output to user",
}


def waterfall_text(traces: list[tr.TurnTrace], q: float = 50, width: int = 50) -> str:
    """Bar for each waterfall mark at the q-th percentile of its offset from vad_end."""
    complete = [t for t in traces if not t.cancelled]
    offsets: dict[str, float] = {}
    for name in tr.WATERFALL:
        vals = [t.ms_since(name) for t in complete if t.ms_since(name) is not None]
        if vals:
            offsets[name] = percentile(vals, q)
    if not offsets:
        return "(no complete turns)"
    scale = max(offsets.values()) or 1.0
    lines = [f"Latency waterfall, p{q:g} offset from end of user speech (n={len(complete)} turns)"]
    for name, ms in offsets.items():
        bar = "#" * max(1, round(width * ms / scale)) if ms > 0 else "|"
        lines.append(f"  {LABELS[name]:<24} {ms:8.1f} ms  {bar}")
    return "\n".join(lines)


def summary_table(summary: dict) -> str:
    lines = [f"runs={summary['runs']} turns={summary['turns']} cancelled={summary['cancelled_turns']}"]
    lines.append(f"  {'metric':<22}{'p50':>9}{'p95':>9}{'p99':>9}{'n':>6}")
    rows = []
    if summary["ttfo_ms"]:
        rows.append(("TTFO", summary["ttfo_ms"]))
    rows += [(f"stage: {k}", v) for k, v in summary["stages_ms"].items()]
    if summary["interrupt_reaction_ms"]:
        rows.append(("interrupt reaction", summary["interrupt_reaction_ms"]))
    for name, s in rows:
        lines.append(f"  {name:<22}{s['p50']:9.1f}{s['p95']:9.1f}{s['p99']:9.1f}{s['n']:6d}")
    across = summary["ttfo_p95_across_runs_ms"]
    if across["median"] is not None:
        sd = f"{across['stdev']:.1f}" if across["stdev"] is not None else "n/a"
        lines.append(
            f"  TTFO p95 across runs: median {across['median']:.1f} ms, stdev {sd} ms, "
            f"range {across['min']:.1f}-{across['max']:.1f} ms"
        )
    if summary.get("ttfo_p95_ci95_ms"):
        lo, hi = summary["ttfo_p95_ci95_ms"]
        lines.append(f"  TTFO p95 bootstrap 95% CI (pooled): {lo:.1f}-{hi:.1f} ms")
    return "\n".join(lines)
