"""Small, dependency-free statistics for latency samples.

Why not just numpy? So the regression gate runs in CI with nothing installed
but the package itself, and so every formula is readable in one file.
"""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

from .tracing import TurnTrace


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (same as numpy's default 'linear' method).
    ``q`` is in [0, 100]."""
    if not values:
        raise ValueError("percentile of empty sequence")
    if not 0 <= q <= 100:
        raise ValueError("q must be in [0, 100]")
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    pos = (len(xs) - 1) * q / 100.0
    lo = math.floor(pos)
    hi = math.ceil(pos)
    frac = pos - lo
    return xs[lo] + (xs[hi] - xs[lo]) * frac


@dataclass
class Summary:
    n: int
    p50: float
    p95: float
    p99: float
    mean: float
    stdev: float

    @classmethod
    def of(cls, values: Sequence[float]) -> "Summary":
        return cls(
            n=len(values),
            p50=percentile(values, 50),
            p95=percentile(values, 95),
            p99=percentile(values, 99),
            mean=statistics.fmean(values),
            stdev=statistics.stdev(values) if len(values) > 1 else 0.0,
        )

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def bootstrap_ci(values: Sequence[float], q: float, iters: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Bootstrap confidence interval for the q-th percentile.
    Resample with replacement, take the percentile each time, report the
    (alpha/2, 1-alpha/2) quantiles of those estimates."""
    rng = random.Random(seed)
    n = len(values)
    if n == 0:
        raise ValueError("empty")
    ests = []
    for _ in range(iters):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        ests.append(percentile(sample, q))
    return percentile(ests, 100 * alpha / 2), percentile(ests, 100 * (1 - alpha / 2))


def summarize(traces: Sequence[TurnTrace]) -> dict:
    """Summary used by reports and the regression gate.

    - ``pooled``: percentiles over every non-cancelled turn of every run.
    - ``per_run``: TTFO p50/p95 for each run separately, so we can see run-to-run
      variance. A single run is never enough; the gate requires several.
    """
    complete = [t for t in traces if not t.cancelled and t.ttfo_ms is not None]
    by_run: dict[str, list[TurnTrace]] = defaultdict(list)
    for t in complete:
        by_run[t.run_id].append(t)

    stage_vals: dict[str, list[float]] = defaultdict(list)
    for t in complete:
        for k, v in t.stage_durations_ms().items():
            stage_vals[k].append(v)

    ttfo = [t.ttfo_ms for t in complete]
    interrupts = [t.interrupt_reaction_ms for t in traces if t.interrupt_reaction_ms is not None]

    out: dict = {
        "runs": len(by_run),
        "turns": len(complete),
        "cancelled_turns": sum(1 for t in traces if t.cancelled),
        "ttfo_ms": Summary.of(ttfo).to_dict() if ttfo else None,
        "ttfo_p95_ci95_ms": list(bootstrap_ci(ttfo, 95)) if len(ttfo) >= 2 else None,
        "stages_ms": {k: Summary.of(v).to_dict() for k, v in stage_vals.items()},
        "interrupt_reaction_ms": Summary.of(interrupts).to_dict() if interrupts else None,
        "per_run": {},
    }
    for run_id, ts in sorted(by_run.items()):
        vals = [t.ttfo_ms for t in ts]
        out["per_run"][run_id] = {"turns": len(vals), "ttfo_p50_ms": percentile(vals, 50), "ttfo_p95_ms": percentile(vals, 95)}
    out.update(playback_gap_stats(complete))
    out.update(cache_stats(traces))
    out.update(bargein_stats(traces))
    p95s = [r["ttfo_p95_ms"] for r in out["per_run"].values()]
    out["ttfo_p95_across_runs_ms"] = {
        "median": statistics.median(p95s) if p95s else None,
        "stdev": statistics.stdev(p95s) if len(p95s) > 1 else None,
        "min": min(p95s) if p95s else None,
        "max": max(p95s) if p95s else None,
    }
    return out


# A pause shorter than this between two phrases is hard to notice. It is a
# chosen threshold, not a measured one; the raw gaps are in each trace.
AUDIBLE_GAP_MS = 150.0


def playback_gap_stats(traces: Sequence[TurnTrace]) -> dict:
    """Silences *inside* a reply: a phrase's audio arrived after the previous
    phrase had already finished playing (the engine keeps a playback clock).
    ``gap_after_first_phrase_ms`` is the pause heard after the first phrase."""
    with_gaps = [t.meta["playback_gaps_ms"] for t in traces if t.meta.get("playback_gaps_ms")]
    if not with_gaps:
        return {}
    first = [g[0] for g in with_gaps]
    worst = [max(g) for g in with_gaps]
    return {"playback_gaps": {
        "turns_with_2plus_phrases": len(with_gaps),
        "gap_after_first_phrase_ms": Summary.of(first).to_dict(),
        "worst_gap_per_turn_ms": Summary.of(worst).to_dict(),
        "audible_threshold_ms": AUDIBLE_GAP_MS,
        "turns_with_audible_gap_pct": round(100 * sum(w >= AUDIBLE_GAP_MS for w in worst) / len(worst), 1),
    }}


def cache_stats(traces: Sequence[TurnTrace]) -> dict:
    """llama-server reports, per request, how many prompt tokens came from its
    cache (``cache_n``) and how many it had to process (``prompt_n``)."""
    rows = [t.meta["llm_server_timings"] for t in traces if isinstance(t.meta.get("llm_server_timings"), dict)
            and "prompt_n" in t.meta["llm_server_timings"]]
    if not rows:
        return {}
    cache = [r.get("cache_n", 0) or 0 for r in rows]
    fresh = [r["prompt_n"] for r in rows]
    total = sum(cache) + sum(fresh)
    return {"llm_cache": {
        "turns": len(rows),
        "prompt_tokens_processed": Summary.of(fresh).to_dict(),
        "reused_pct": round(100 * sum(cache) / total, 1) if total else None,
        # A turn is a "miss" when less than half of its prompt came from the cache.
        "miss_turns": sum(1 for c, f in zip(cache, fresh) if c < f),
    }}


def bargein_stats(traces: Sequence[TurnTrace]) -> dict:
    from .tracing import BARGE_IN_DETECTED, BARGE_IN_ONSET, BARGE_IN_SILENCED

    detect = [t.ms_since(BARGE_IN_DETECTED, origin=BARGE_IN_ONSET) for t in traces]
    total = [t.ms_since(BARGE_IN_SILENCED, origin=BARGE_IN_ONSET) for t in traces]
    detect = [v for v in detect if v is not None]
    total = [v for v in total if v is not None]
    after = [t.ttfo_ms for t in traces if t.meta.get("after_barge_in") and t.ttfo_ms is not None]
    out: dict = {}
    if total:
        out["barge_in_ms"] = {
            "onset_to_detect": Summary.of(detect).to_dict(),
            "onset_to_silence": Summary.of(total).to_dict(),
        }
    if after:
        out["ttfo_after_barge_in_ms"] = Summary.of(after).to_dict()
    return out
