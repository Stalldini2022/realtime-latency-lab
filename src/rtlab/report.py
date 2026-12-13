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


def _row(name: str, s: dict | None) -> str:
    if not s:
        return f"  {name:<30}{'n/a':>9}"
    return f"  {name:<30}{s['p50']:9.1f}{s['p95']:9.1f}{s['p99']:9.1f}{s['n']:6d}"


def extras_text(summary: dict) -> str:
    """Weekend 3 extras: pauses inside replies, prompt cache use, barge-in."""
    lines = []
    g = summary.get("playback_gaps")
    if g:
        lines.append(f"  Pauses inside replies ({g['turns_with_2plus_phrases']} turns with 2+ phrases; "
                     f"{g['turns_with_audible_gap_pct']}% had a gap >= {g['audible_threshold_ms']:.0f} ms)")
        lines.append(f"  {'':<30}{'p50':>9}{'p95':>9}{'p99':>9}{'n':>6}")
        lines.append(_row("gap after first phrase (ms)", g["gap_after_first_phrase_ms"]))
        lines.append(_row("worst gap per turn (ms)", g["worst_gap_per_turn_ms"]))
    c = summary.get("llm_cache")
    if c:
        pt = c["prompt_tokens_processed"]
        lines.append(f"  Prompt cache: {c['reused_pct']}% of prompt tokens reused; {c['miss_turns']} of {c['turns']} turns "
                     f"were misses; tokens processed p50 {pt['p50']:.0f}, p95 {pt['p95']:.0f}")
    return "\n".join(lines)


def bargein_text(summary: dict) -> str:
    c = summary.get("bargein_counts", {})
    lines = [f"Barge-in trials: {c.get('trials', 0)}  interrupted: {c.get('interrupted', 0)}  "
             f"(of which after generation ended, audio still playing: {c.get('cut_during_playback', 0)})  "
             f"reply already over: {c.get('finished_before_interrupt', 0)}  VAD missed: {c.get('vad_missed', 0)}"]
    lines.append(f"  {'':<30}{'p50':>9}{'p95':>9}{'p99':>9}{'n':>6}")
    b = summary.get("barge_in_ms") or {}
    lines.append(_row("onset -> VAD detects (ms)", b.get("onset_to_detect")))
    lines.append(_row("detect -> silent (ms)", summary.get("interrupt_reaction_ms")))
    lines.append(_row("onset -> silent (ms)", b.get("onset_to_silence")))
    lines.append(_row("TTFO of the next turn (ms)", summary.get("ttfo_after_barge_in_ms")))
    return "\n".join(lines)


def cache_text(traces: list[tr.TurnTrace]) -> str:
    """One line per turn: was the prompt served from llama-server's cache?"""
    lines = ["run      turn  cached  processed  prompt_ms  llm_ttft_ms  prompt_msgs   note"]
    prev_run = None
    for t in traces:
        tm = t.meta.get("llm_server_timings") or {}
        if "prompt_n" not in tm:
            continue
        cached, fresh = tm.get("cache_n", 0) or 0, tm["prompt_n"]
        ttft = t.stage_durations_ms().get("llm_ttft")
        note = "MISS" if cached < fresh else ""
        if prev_run is not None and t.run_id != prev_run:
            lines.append("")
        prev_run = t.run_id
        hist = t.meta.get("prompt_messages", "")
        lines.append(f"{t.run_id[-3:]:<8} {t.meta.get('conversation_turn', ''):>4}  {cached:>6}  {fresh:>9}  "
                     f"{tm.get('prompt_ms', 0):>9.0f}  {ttft if ttft is not None else float('nan'):>11.0f}  {hist!s:>12}  {note}")
    lines.append("")
    lines.append("cached = prompt tokens reused from llama-server's cache; processed = tokens it had to read again.")
    lines.append("A MISS late in a conversation usually means the start of the prompt changed (old turns dropped),")
    lines.append("or the request landed in a different server slot.")
    return "\n".join(lines)


def answers_text(summary: dict) -> str:
    lines = [f"answers: {summary['n']} prompts, model {summary.get('llm_label')}, config {summary.get('config')}"]
    for k, label in (("words", "spoken words per reply"), ("ttft_ms", "first token (ms)"),
                     ("prompt_tok_per_s", "prompt processing (tok/s)"), ("gen_tok_per_s", "generation (tok/s)")):
        s = summary.get(k)
        if s:
            lines.append(f"  {label:<28} mean {s['mean']:8.1f}   p50 {s['p50']:8.1f}   p95 {s['p95']:8.1f}")
    if summary.get("hit_max_tokens"):
        lines.append(f"  {summary['hit_max_tokens']} replies stopped at max_tokens (cut off mid-answer)")
    return "\n".join(lines)


def judged_text(summary: dict) -> str:
    lo, hi = summary.get("mean_ci95") or (float("nan"), float("nan"))
    lines = [f"judge {summary['judge_model']}: {summary['scored']} scored, {summary['unparsed']} unparseable",
             f"  mean score {summary['mean']:.2f} / 10  (95% CI {lo:.2f}-{hi:.2f})   median {summary['median']:.1f}",
             f"  scored 8 or more: {summary['pct_8_plus']:.0f}%   scored 5 or less: {summary['pct_5_or_less']:.0f}%"]
    if summary.get("lowest"):
        lines.append("  lowest-scored prompts (read these replies yourself):")
        for row in summary["lowest"]:
            lines.append(f"    {row['id']}: {row['score']}  {row['prompt'][:60]}")
    return "\n".join(lines)


def pairwise_text(summary: dict) -> str:
    n = summary["prompts"]
    return "\n".join([
        f"judge {summary['judge_model']}: A = {summary['a_label']}, B = {summary['b_label']}, {n} prompts, each judged in both orders",
        f"  A better: {summary['a_wins']}   tie: {summary['ties']}   B better: {summary['b_wins']}",
        f"  B win-or-tie rate: {summary['b_win_or_tie_pct']:.0f}%   "
        f"(judge picked the same winner in both orders on {summary['order_consistent_pct']:.0f}% of prompts)",
        f"  verdict: {summary['verdict']}",
    ])
