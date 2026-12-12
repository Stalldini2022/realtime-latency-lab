"""Benchmarks with real models on the fixed test set, and live mic mode.

``run_bench``: for each run, every test clip goes through VAD (to find the end
of the turn), then the engine with real STT / LLM / TTS. Each clip is a fresh
one-turn conversation so clips don't influence each other. Output playback is
simulated in real time (``pace=1``) so later phrases are generated while
earlier ones "play", like they would on speakers.

``run_live``: microphone + speakers, full duplex with barge-in. Use headphones,
otherwise the assistant's own voice reaches the mic and interrupts itself.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import platform
import time
from pathlib import Path

import numpy as np

from . import stats, testset
from . import tracing as tr
from .audio import vad as vadmod
from .audio.io import f32_to_pcm16, read_wav_16k_mono
from .engine import STAIRCASE, Engine
from .stages.base import AudioClip
from .stages.fake import RecordingSink

log = logging.getLogger(__name__)


def build_stages(args):
    from .stages.real import FasterWhisperSTT, KokoroTTS, LlamaServerLLM

    t0 = time.perf_counter()
    stt = FasterWhisperSTT(model=args.stt_model, device=args.stt_device, compute_type=args.stt_compute, cpu_threads=args.stt_threads)
    llm = LlamaServerLLM(base_url=args.llm_url, max_tokens=args.max_tokens, cache_prompt=args.cache_prompt)
    tts = KokoroTTS(voice=args.voice, espeak_fallback=args.espeak_fallback, threads=args.tts_threads)
    log.info("models loaded in %.1f s", time.perf_counter() - t0)
    return stt, llm, tts


def stage_meta(args) -> dict:
    return {
        "stt": {"engine": "faster-whisper", "model": args.stt_model, "device": args.stt_device, "compute_type": args.stt_compute, "cpu_threads": args.stt_threads},
        "llm": {"engine": "llama-server", "url": args.llm_url, "max_tokens": args.max_tokens, "temperature": 0.0, "cache_prompt": args.cache_prompt, "model_label": args.llm_label},
        "tts": {"engine": "kokoro", "voice": args.voice, "espeak_fallback": args.espeak_fallback, "threads_requested": args.tts_threads},
        "vad": {"engine": "silero-vad", "threshold": args.vad_threshold, "hangover_ms": args.hangover_ms},
        "env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OMP_WAIT_POLICY", "MKL_NUM_THREADS") if os.environ.get(k)},
        "machine": {"platform": platform.platform(), "processor": platform.processor(), "label": args.machine_label},
    }


async def _llm_model_id(llm) -> str | None:
    try:
        info = await llm.model_info()
        return (info.get("data") or [{}])[0].get("id")
    except Exception:  # noqa: BLE001
        return None


async def run_bench(args) -> tuple[list[Path], dict]:
    ts = testset.load(args.testset)
    detector = vadmod.EndOfTurnDetector(vadmod.SileroScorer(), threshold=args.vad_threshold, hangover_ms=args.hangover_ms)

    # VAD once per clip: where does the turn end, and how long did VAD take?
    prepared = []
    for c in ts.clips:
        audio = read_wav_16k_mono(c.path)
        t0 = time.perf_counter()
        turn = vadmod.find_turn(detector, audio)
        vad_ms = (time.perf_counter() - t0) * 1000
        if turn is None:
            raise RuntimeError(f"VAD found no speech in {c.path}")
        start, end = turn
        speech = audio[: min(end, len(audio))]
        prepared.append((c, AudioClip(pcm=f32_to_pcm16(speech), clip_id=c.id, reference_text=c.text),
                         {"speech_start_s": start / 16000, "turn_end_s": end / 16000, "vad_compute_ms_whole_clip": round(vad_ms, 2)}))

    stt, llm, tts = build_stages(args)
    model_id = await _llm_model_id(llm)
    config = STAIRCASE[args.config]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = []

    # Warm-up turns: first calls pay one-time costs (graph setup, caches). Not recorded.
    warm_tracer = tr.Tracer(run_id="warmup")
    warm = Engine(stt, llm, tts, RecordingSink(), warm_tracer, config)
    for _, clip, _ in prepared[: args.warmup]:
        await warm.on_turn_end(clip)
        await warm.wait_turn()

    for r in range(args.runs):
        tracer = tr.Tracer(run_id=f"{args.config}-r{r:02d}")
        sink = RecordingSink(pace=args.pace)
        engine = Engine(stt, llm, tts, sink, tracer, config)
        for i, (c, clip, vmeta) in enumerate(prepared):
            if not args.conversation:
                engine.history.clear()  # each clip is its own one-turn conversation
            trace_turn_index = i if args.conversation else 0
            trace = await engine.on_turn_end(clip)
            await engine.wait_turn()
            trace.meta.update(vmeta)
            trace.meta["reference"] = c.text
            trace.meta["conversation_turn"] = trace_turn_index
            trace.meta["reply"] = engine.history[-1]["content"] if engine.history else ""
            if getattr(llm, "last_timings", None):
                trace.meta["llm_server_timings"] = llm.last_timings
        files.append(tracer.write_jsonl(out / f"run_{r:02d}.jsonl"))
        print(f"run {r + 1}/{args.runs} done")

    traces = tr.read_jsonl(files)
    summary = stats.summarize(traces)
    refs = [t.meta["reference"] for t in traces]
    hyps = [t.meta.get("transcript", "") for t in traces]
    summary["stt_wer"] = testset.wer(refs, hyps)
    summary["tts_rtf"] = getattr(tts, "rtf", None)
    summary["end_of_turn_hangover_ms"] = args.hangover_ms
    summary["stages_config"] = stage_meta(args)
    summary["stages_config"]["llm"]["server_model_id"] = model_id
    summary["testset"] = {"version": ts.version, "manifest_sha256": ts.manifest_sha256, "clips": len(ts.clips)}
    summary["warmup_turns"] = args.warmup
    summary["conversation_mode"] = bool(args.conversation)
    summary["stages_config"]["tts"]["threads_used"] = getattr(tts, "threads", None)
    summary["engine_config"] = {k: v for k, v in config.__dict__.items() if k != "system_prompt"}
    summary["engine_config"]["system_prompt_sha256"] = __import__("hashlib").sha256(config.system_prompt.encode()).hexdigest()[:16]
    await llm.aclose()
    return files, summary


async def run_live(args) -> Path:
    """Talk to the pipeline with a microphone and speakers (headphones!)."""
    from .audio.io import MicStream, SpeakerSink

    loop = asyncio.get_running_loop()
    q: asyncio.Queue[np.ndarray] = asyncio.Queue()
    # Open audio devices before loading models, so a device problem fails fast.
    sink = SpeakerSink(sample_rate=24000, device=args.output_device)
    mic = MicStream(lambda f: loop.call_soon_threadsafe(q.put_nowait, f), frame=vadmod.FRAME, device=args.input_device)
    for label, d in (("speaker", sink.device), ("mic", mic.device)):
        print(f"{label}: [{d.index}] {d.name} ({d.hostapi}, {d.samplerate} Hz, {d.channels} ch)")

    stt, llm, tts = build_stages(args)
    tracer = tr.Tracer(run_id=f"live-{args.config}-{int(time.time())}")
    engine = Engine(stt, llm, tts, sink, tracer, STAIRCASE[args.config])
    detector = vadmod.EndOfTurnDetector(vadmod.SileroScorer(), threshold=args.vad_threshold, hangover_ms=args.hangover_ms)

    preroll = int(0.3 * 16000)
    history = np.zeros(0, dtype=np.float32)  # audio since a bit before speech start
    recording = False
    print("Listening. Speak, pause to let it answer, talk over it to interrupt. Ctrl+C to quit.")
    if True:
        try:
            while True:
                frame = await q.get()
                history = np.concatenate([history, frame]) if recording else np.concatenate([history, frame])[-preroll:]
                ev = detector.feed(frame)
                if ev is None:
                    continue
                if ev.kind == "speech_start":
                    recording = True
                    if engine.state.name in ("THINKING", "SPEAKING") or sink.playing:
                        print("  [barge-in]")
                    await engine.on_speech_start()
                    await sink.stop()  # also covers audio still buffered after the turn finished
                elif ev.kind == "turn_end" and recording:
                    recording = False
                    clip = AudioClip(pcm=f32_to_pcm16(history), clip_id="live")
                    history = np.zeros(0, dtype=np.float32)
                    trace = await engine.on_turn_end(clip)
                    asyncio.create_task(_print_turn(engine, trace))
        except (KeyboardInterrupt, asyncio.CancelledError):
            pass
        finally:
            await engine.shutdown()
            mic.close()
            sink.close()
            await llm.aclose()
    out = Path(args.out or "results/live") / f"{tracer.run_id}.jsonl"
    return tracer.write_jsonl(out)


async def _print_turn(engine: Engine, trace: tr.TurnTrace) -> None:
    task = engine.current_task
    if task is None:
        return
    try:
        await task
    except BaseException:  # noqa: BLE001
        pass
    wf = {k: round(v) for k, v in trace.waterfall_ms().items()}
    status = "interrupted" if trace.cancelled else "done"
    print(f"  you: {trace.meta.get('transcript', '')!r}")
    print(f"  turn {status}; waterfall ms: {json.dumps(wf)}")
