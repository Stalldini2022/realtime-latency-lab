"""Command line entry point: ``rtlab``.

    rtlab dryrun  --config v1 --runs 5          # fake stages, exercises tracing end to end
    rtlab report  results/.../run_*.jsonl        # summary table + waterfall
    rtlab gate    --baseline A.json --candidate B.json   # exit 1 on p95 TTFO regression
    rtlab record  --prompts testset/prompts_v1.txt       # record the test set
    rtlab bench   --config v0 --runs 5                   # real models on the test set
    rtlab talk    --config v2                            # live: mic + headphones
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


def _add_stage_args(a: argparse.ArgumentParser) -> None:
    a.add_argument("--config", choices=list(STAIRCASE), default="v0")
    a.add_argument("--llm-url", default="http://127.0.0.1:8080", help="llama-server address")
    a.add_argument("--llm-label", default="Qwen3-4B-Instruct-2507-Q4_K_M", help="model file you started llama-server with (recorded in results)")
    a.add_argument("--max-tokens", type=int, default=150)
    a.add_argument("--cache-prompt", action="store_true", help="enable llama-server prompt caching (staircase v4)")
    a.add_argument("--stt-model", default="base.en")
    a.add_argument("--stt-device", default="cpu")
    a.add_argument("--stt-compute", default="int8")
    a.add_argument("--stt-threads", type=int, default=0, help="CPU threads for STT (0 = library default)")
    a.add_argument("--tts-threads", type=int, default=0, help="CPU threads for Kokoro/PyTorch (0 = library default)")
    a.add_argument("--voice", default="af_heart")
    a.add_argument("--espeak-fallback", action="store_true", help="opt in to the GPL espeak-ng fallback for unknown words")
    a.add_argument("--vad-threshold", type=float, default=0.5)
    a.add_argument("--hangover-ms", type=int, default=400, help="silence needed to end the user's turn")
    a.add_argument("--machine-label", default="laptop", help="recorded in results, e.g. laptop, rtx4090, h100")


def cmd_bench(args: argparse.Namespace, argv: list[str]) -> int:
    from .bench import run_bench

    if args.runs < 3:
        print("note: fewer than 3 runs can't be gated; use --runs 5 for results you will publish", file=sys.stderr)
    files, summary = asyncio.run(run_bench(args))
    summary["meta"] = run_metadata(argv, synthetic=False, config=args.config)
    out = Path(args.out)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    traces = tr.read_jsonl(files)
    print(report.summary_table(summary))
    print(f"  STT word error rate: {summary['stt_wer']:.3f}   TTS real-time factor: {summary['tts_rtf']:.3f}"
          if summary.get("tts_rtf") is not None else f"  STT word error rate: {summary['stt_wer']:.3f}")
    print(f"  (end-of-turn hangover adds {summary['end_of_turn_hangover_ms']} ms before TTFO's clock starts)")
    print()
    print(report.waterfall_text(traces))
    print(f"\nwrote {len(files)} run files and summary.json to {out}")
    return 0


def cmd_talk(args: argparse.Namespace, argv: list[str]) -> int:
    from .bench import run_live

    try:
        path = asyncio.run(run_live(args))
    except KeyboardInterrupt:
        return 0
    print(f"traces written to {path}")
    return 0


def cmd_devices(args: argparse.Namespace, argv: list[str]) -> int:
    import sounddevice as sd

    from .audio.devices import candidates, device_table

    print(device_table(sd))
    for kind in ("output", "input"):
        c = candidates(sd, kind)
        if c:
            print(f"default {kind} that `rtlab talk` tries first: [{c[0].index}] {c[0].name} ({c[0].hostapi}, {c[0].samplerate} Hz)")
    return 0


def cmd_chart(args: argparse.Namespace, argv: list[str]) -> int:
    from .charts import make_charts

    for path in make_charts(args.folders, args.out, args.title, command="rtlab " + " ".join(argv)):
        print(f"wrote {path}")
    return 0


def cmd_record(args: argparse.Namespace, argv: list[str]) -> int:
    from .testset import record_interactive

    m = record_interactive(args.prompts, args.out, args.version, only=args.only, device=args.input_device)
    print(f"manifest written: {m}")
    return 0


def cmd_manifest(args: argparse.Namespace, argv: list[str]) -> int:
    from .testset import build_manifest, read_prompts

    m = build_manifest(args.out, args.version, dict(read_prompts(args.prompts)))
    print(f"manifest written: {m}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(prog="rtlab", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("dryrun", help="run the engine with fake stages (synthetic timings)")
    d.add_argument("--config", choices=list(STAIRCASE), default="v1")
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

    b = sub.add_parser("bench", help="real models on the fixed test set")
    _add_stage_args(b)
    b.add_argument("--testset", default="testset/manifest.json")
    b.add_argument("--runs", type=int, default=5)
    b.add_argument("--warmup", type=int, default=2)
    b.add_argument("--pace", type=float, default=1.0, help="simulated playback speed; 1 = real time, 0 = don't wait")
    b.add_argument("--out", required=True, help="e.g. results/latest/laptop-v0")
    b.add_argument("--conversation", action="store_true",
                   help="play all clips as one growing conversation (history kept) instead of one-turn conversations; used to measure prompt caching")

    t = sub.add_parser("talk", help="live conversation: microphone + headphones")
    _add_stage_args(t)
    t.add_argument("--out", default="results/live")
    t.add_argument("--output-device", help="index or part of the name (see `rtlab devices`)")
    t.add_argument("--input-device", help="index or part of the name (see `rtlab devices`)")

    sub.add_parser("devices", help="list audio devices and which ones `talk` would use")

    ch = sub.add_parser("chart", help="staircase and stage charts (PNG) from result folders")
    ch.add_argument("folders", nargs="+", help="result folders containing summary.json, in staircase order")
    ch.add_argument("--out", default="docs/img")
    ch.add_argument("--title", default="laptop")

    rec = sub.add_parser("record", help="record test clips from the microphone")
    rec.add_argument("--prompts", default="testset/prompts_v1.txt")
    rec.add_argument("--out", default="testset")
    rec.add_argument("--version", default="v1")
    rec.add_argument("--only", nargs="*", help="re-record just these clip ids")
    rec.add_argument("--input-device", help="index or part of the name (see `rtlab devices`)")

    man = sub.add_parser("manifest", help="rebuild testset/manifest.json from clips/*.wav")
    man.add_argument("--prompts", default="testset/prompts_v1.txt")
    man.add_argument("--out", default="testset")
    man.add_argument("--version", default="v1")

    args = p.parse_args(argv)
    t0 = time.perf_counter()
    try:
        rc = _dispatch(args, argv)
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ == "AudioDeviceError":
            print(f"\nAUDIO DEVICE ERROR: {e}", file=sys.stderr)
            return 2
        raise
    if args.cmd in ("dryrun", "bench"):
        print(f"(took {time.perf_counter() - t0:.1f} s)")
    return rc


def _dispatch(args: argparse.Namespace, argv: list[str]) -> int:
    return {"dryrun": cmd_dryrun, "report": cmd_report, "gate": cmd_gate, "bench": cmd_bench, "talk": cmd_talk,
          "record": cmd_record, "manifest": cmd_manifest, "devices": cmd_devices, "chart": cmd_chart}[args.cmd](args, argv)


if __name__ == "__main__":
    raise SystemExit(main())
