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
    p95s = [r["ttfo_p95_ms"] for r in out["per_run"].values()]
    out["ttfo_p95_across_runs_ms"] = {
        "median": statistics.median(p95s) if p95s else None,
        "stdev": statistics.stdev(p95s) if len(p95s) > 1 else None,
        "min": min(p95s) if p95s else None,
        "max": max(p95s) if p95s else None,
    }
    return out
