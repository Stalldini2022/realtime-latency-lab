"""Command line entry point: ``rtlab``.

    rtlab dryrun  --config v1 --runs 5          # fake stages, exercises tracing end to end
    rtlab report  results/.../run_*.jsonl        # summary table + waterfall
    rtlab gate    --baseline A.json --candidate B.json   # exit 1 on p95 TTFO regression
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import platform
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from . import __version__, gate, report, stats
from . import tracing as tr
from .engine import STAIRCASE, Engine
from .stages.base import AudioClip
from .stages.fake import FakeLLM, FakeSTT, FakeTTS, RecordingSink

SYNTHETIC_BANNER = "SYNTHETIC: fake stages with sleep() delays. Not a benchmark; never publish these numbers."

DRYRUN_UTTERANCES = [
    "What's the weather like for a walk this afternoon?",
    "Can you remind me how long to boil an egg?",
    "Tell me a fun fact about octopuses.",
    "How do I say thank you in Spanish?",
    "What's a good name for a gray cat?",
    "Give me one tip for sleeping better.",
]


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:  # noqa: BLE001
        return None


def run_metadata(argv: list[str], **extra) -> dict:
    return {
        "command": "rtlab " + " ".join(argv),
        "git_commit": _git_commit(),
        "rtlab_version": __version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "python": platform.python_version(),
        **extra,
    }


async def _dryrun_once(config_label: str, run_idx: int, seed: int, barge_in: bool, time_scale: float = 1.0) -> tr.Tracer:
    rng = random.Random(seed * 1000 + run_idx)
    stt, llm, tts, sink = FakeSTT(), FakeLLM(), FakeTTS(), RecordingSink(pace=time_scale)
    llm.reply = "Good question, and I can help with that right now. Here is a short answer for you."
    tracer = tr.Tracer(run_id=f"{config_label}-r{run_idx:02d}", meta={"synthetic": True})
    engine = Engine(stt, llm, tts, sink, tracer, STAIRCASE[config_label])

    for i, text in enumerate(DRYRUN_UTTERANCES):
        # +/-20% jitter so the dry run has variance like a real system would.
        j = lambda base: base * time_scale * rng.uniform(0.8, 1.2)  # noqa: E731
        stt.delay_s = j(0.05)
        llm.first_token_delay_s = j(0.08)
        llm.per_token_delay_s = j(0.01)
        tts.first_chunk_delay_s = j(0.04)
        clip = AudioClip(pcm=b"", clip_id=f"dry-{i:02d}", reference_text=text)
        await engine.on_speech_start()
        await engine.on_turn_end(clip)
        await engine.wait_turn()

    if barge_in:
        llm.reply = "Octopuses are fascinating. " * 6
        await engine.on_speech_start()
        trace = await engine.on_turn_end(AudioClip(pcm=b"", clip_id="dry-barge", reference_text="Tell me about octopuses."))
        # Interrupt shortly after the system becomes audible.
        while tr.FIRST_OUTPUT not in trace.marks_ns:
            await asyncio.sleep(0.002)
        await asyncio.sleep(0.05 * time_scale)
        await engine.on_speech_start()
    await engine.shutdown()
    return tracer


def cmd_dryrun(args: argparse.Namespace, argv: list[str]) -> int:
    out = Path(args.out or f"results/synthetic/{args.config}")
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for r in range(args.runs):
        tracer = asyncio.run(_dryrun_once(args.config, r, args.seed, barge_in=not args.no_barge_in, time_scale=args.time_scale))
        files.append(tracer.write_jsonl(out / f"run_{r:02d}.jsonl"))
    traces = tr.read_jsonl(files)
    summary = stats.summarize(traces)
    summary["meta"] = run_metadata(argv, synthetic=True, config=args.config, time_scale=args.time_scale)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(SYNTHETIC_BANNER)
    print(report.summary_table(summary))
    print()
    print(report.waterfall_text(traces))
    print(f"\nwrote {len(files)} run files and summary.json to {out}")
    return 0


def cmd_report(args: argparse.Namespace, argv: list[str]) -> int:
    paths = [p for pat in args.paths for p in sorted(glob.glob(pat))]
    if not paths:
        print("no files matched", file=sys.stderr)
        return 2
    traces = tr.read_jsonl(paths)
    summary = stats.summarize(traces)
    print(report.summary_table(summary))
    print()
    print(report.waterfall_text(traces, q=args.percentile))
    if args.json:
        summary["meta"] = run_metadata(argv, sources=paths)
        Path(args.json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


def cmd_gate(args: argparse.Namespace, argv: list[str]) -> int:
    base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    cand = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
    try:
        res = gate.check(base, cand, rel_tol=args.rel_tol, abs_tol_ms=args.abs_tol_ms, k_stdev=args.k_stdev, min_runs=args.min_runs)
    except gate.GateError as e:
        print(f"GATE ERROR: {e}", file=sys.stderr)
        return 2
    print(res.message)
    return 0 if res.passed else 1


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(prog="rtlab", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("dryrun", help="run the engine with fake stages (synthetic timings)")
    d.add_argument("--config", choices=sorted(STAIRCASE), default="v1")
    d.add_argument("--runs", type=int, default=5)
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--out")
    d.add_argument("--no-barge-in", action="store_true")
    d.add_argument("--time-scale", type=float, default=1.0, help="multiply all fake delays (tests use <1)")

    r = sub.add_parser("report", help="summarize trace JSONL files")
    r.add_argument("paths", nargs="+", help="files or glob patterns (quote globs on Windows)")
    r.add_argument("--percentile", type=float, default=50)
    r.add_argument("--json", help="also write summary JSON here")

    g = sub.add_parser("gate", help="fail if p95 TTFO regressed beyond noise")
    g.add_argument("--baseline", required=True)
    g.add_argument("--candidate", required=True)
    g.add_argument("--rel-tol", type=float, default=0.05)
    g.add_argument("--abs-tol-ms", type=float, default=10.0)
    g.add_argument("--k-stdev", type=float, default=2.0)
    g.add_argument("--min-runs", type=int, default=3)

    args = p.parse_args(argv)
    t0 = time.perf_counter()
    rc = {"dryrun": cmd_dryrun, "report": cmd_report, "gate": cmd_gate}[args.cmd](args, argv)
    if args.cmd == "dryrun":
        print(f"(took {time.perf_counter() - t0:.1f} s)")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
