"""Latency regression gate.

Compares a candidate summary against a committed baseline summary and fails
when p95 TTFO got worse by more than the noise band.

Noise band = max(abs_tol_ms, rel_tol * baseline, k * stdev of baseline's per-run p95)

The three terms cover three kinds of noise:
- ``abs_tol_ms``: timer/scheduler jitter that is the same size regardless of speed;
- ``rel_tol``: "a few percent" variation that scales with the number;
- ``k * stdev``: the run-to-run spread we actually observed on this hardware.

We compare the *median of per-run p95s*, not one pooled number, so one unlucky
run cannot pass or fail the gate on its own. Both sides need at least
``min_runs`` runs, because a single run is never evidence.
"""

from __future__ import annotations

from dataclasses import dataclass


class GateError(ValueError):
    pass


@dataclass
class GateResult:
    passed: bool
    baseline_p95_ms: float
    candidate_p95_ms: float
    allowed_ms: float
    noise_band_ms: float
    message: str


def check(
    baseline: dict,
    candidate: dict,
    *,
    rel_tol: float = 0.05,
    abs_tol_ms: float = 10.0,
    k_stdev: float = 2.0,
    min_runs: int = 3,
) -> GateResult:
    for name, s in (("baseline", baseline), ("candidate", candidate)):
        if s.get("runs", 0) < min_runs:
            raise GateError(f"{name} has {s.get('runs', 0)} run(s); need at least {min_runs}. Never gate on a single run.")
    b = baseline["ttfo_p95_across_runs_ms"]
    c = candidate["ttfo_p95_across_runs_ms"]
    base, cand = b["median"], c["median"]
    band = max(abs_tol_ms, rel_tol * base, k_stdev * (b.get("stdev") or 0.0))
    allowed = base + band
    passed = cand <= allowed
    verdict = "PASS" if passed else "FAIL"
    msg = (
        f"{verdict}: p95 TTFO (median of per-run p95) candidate {cand:.1f} ms vs baseline {base:.1f} ms; "
        f"noise band {band:.1f} ms, limit {allowed:.1f} ms"
    )
    return GateResult(passed, base, cand, allowed, band, msg)
