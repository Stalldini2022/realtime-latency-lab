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
import dataclasses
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
from .stages.fake import BufferedSink, RecordingSink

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
        "sink": getattr(args, "sink", None),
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


def engine_config(args):
    """The staircase config, with ``--history-trim`` applied if given."""
    config = STAIRCASE[args.config]
    if getattr(args, "history_trim", None):
        config = dataclasses.replace(config, history_trim=args.history_trim)
    return config


def make_sink(args):
    if getattr(args, "sink", "paced") == "buffered":
        return BufferedSink()
    return RecordingSink(pace=args.pace)


async def llm_props(llm) -> dict:
    """A few facts from llama-server's /props (slots matter for prompt caching)."""
    try:
        r = await llm.client.get(llm.base_url + "/props")
        r.raise_for_status()
        p = r.json()
        return {k: p.get(k) for k in ("total_slots", "model_path", "build_info") if k in p} | (
            {"n_ctx": (p.get("default_generation_settings") or {}).get("n_ctx")} if p.get("default_generation_settings") else {})
    except Exception:  # noqa: BLE001
        return {}


def prepare_clips(ts, detector) -> list:
    """VAD once per clip: where does the turn end, and how long did VAD take?"""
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
    return prepared


async def run_bench(args) -> tuple[list[Path], dict]:
    ts = testset.load(args.testset)
    detector = vadmod.EndOfTurnDetector(vadmod.SileroScorer(), threshold=args.vad_threshold, hangover_ms=args.hangover_ms)
    prepared = prepare_clips(ts, detector)

    stt, llm, tts = build_stages(args)
    model_id = await _llm_model_id(llm)
    props = await llm_props(llm)
    config = engine_config(args)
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
        sink = make_sink(args)
        engine = Engine(stt, llm, tts, sink, tracer, config)
        for i, (c, clip, vmeta) in enumerate(prepared):
            if not args.conversation:
                engine.history.clear()  # each clip is its own one-turn conversation
            trace_turn_index = i if args.conversation else 0
            trace = await engine.on_turn_end(clip)
            await engine.wait_turn()
            if isinstance(sink, BufferedSink) and args.pace > 0:
                await sink.drain()  # let the reply "finish playing" before the next clip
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
    summary["stages_config"]["llm"]["server_props"] = props
    summary["testset"] = {"version": ts.version, "manifest_sha256": ts.manifest_sha256, "clips": len(ts.clips)}
    summary["warmup_turns"] = args.warmup
    summary["conversation_mode"] = bool(args.conversation)
    summary["stages_config"]["tts"]["threads_used"] = getattr(tts, "threads", None)
    summary["engine_config"] = engine_config_meta(config)
    if hasattr(llm, "aclose"):
        await llm.aclose()
    return files, summary


def engine_config_meta(config) -> dict:
    import hashlib

    meta = {k: v for k, v in config.__dict__.items() if k != "system_prompt"}
    meta["system_prompt_sha256"] = hashlib.sha256(config.system_prompt.encode()).hexdigest()[:16]
    return meta


async def _until(cond, poll_s: float = 0.005) -> None:
    while not cond():
        await asyncio.sleep(poll_s)


async def run_bargein(args) -> tuple[list[Path], dict]:
    """Scripted interruptions with recorded clips.

    For each test clip: start the reply, wait a random 0.8-2.5 s after it
    becomes audible, then play an *interrupter* clip ("wait, stop") into a live
    VAD in real time, 32 ms frame by 32 ms frame, like a microphone would.
    Three moments are traced on the interrupted turn:

    - ``barge_in_onset``: the interrupting speech starts (from offline VAD of that clip);
    - ``barge_in_detected``: live VAD fires speech_start and the engine is told;
    - ``barge_in_silenced``: every in-flight task is cancelled and output is stopped.

    onset -> detected is the VAD's cost (it needs ~96 ms of speech to be sure);
    detected -> silenced is the engine's cost. Then the interrupter's own turn
    runs until it is audible, so we also see how quickly the system answers
    *after* an interruption (a TTS thread may still be finishing in the background).
    """
    import random

    from .audio.vad import FRAME, SAMPLE_RATE, EndOfTurnDetector, find_turn, frames

    rng = random.Random(args.seed)
    scorer = vadmod.SileroScorer()
    detector = EndOfTurnDetector(scorer, threshold=args.vad_threshold, hangover_ms=args.hangover_ms)
    ts = testset.load(args.testset)
    prepared = prepare_clips(ts, detector)

    inter_ts = testset.load(args.interrupters)
    interrupters = []
    for c in inter_ts.clips:
        audio = read_wav_16k_mono(c.path)
        turn = find_turn(detector, audio)
        if turn is None:
            raise RuntimeError(f"VAD found no speech in {c.path}")
        lead = min(turn[0], int(0.3 * SAMPLE_RATE))  # keep 300 ms of room tone before the speech
        piece = audio[turn[0] - lead:]
        interrupters.append((c, piece, lead))

    stt, llm, tts = build_stages(args)
    model_id = await _llm_model_id(llm)
    config = engine_config(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = []
    counts = {"trials": 0, "interrupted": 0, "finished_before_interrupt": 0, "vad_missed": 0, "cut_during_playback": 0}

    warm = Engine(stt, llm, tts, RecordingSink(), tr.Tracer(run_id="warmup"), config)
    for _, clip, _ in prepared[: args.warmup]:
        await warm.on_turn_end(clip)
        await warm.wait_turn()

    for r in range(args.runs):
        tracer = tr.Tracer(run_id=f"{args.config}-bargein-r{r:02d}")
        sink = BufferedSink()
        engine = Engine(stt, llm, tts, sink, tracer, config)
        for i, (c, clip, vmeta) in enumerate(prepared):
            counts["trials"] += 1
            engine.history.clear()
            trace = await engine.on_turn_end(clip)
            trace.meta.update(vmeta)
            task = engine.current_task
            await _until(lambda: tr.FIRST_OUTPUT in trace.marks_ns or task.done())
            if tr.FIRST_OUTPUT not in trace.marks_ns:
                await engine.wait_turn()
                trace.meta["bargein"] = "no_output"
                continue
            delay_s = rng.uniform(*args.after_ms) / 1000
            trace.meta["interrupt_after_ms"] = round(delay_s * 1000)
            await asyncio.sleep(delay_s)
            if not (engine.state.name in ("THINKING", "SPEAKING") or sink.playing):
                trace.meta["bargein"] = "finished_before_interrupt"
                counts["finished_before_interrupt"] += 1
                await engine.wait_turn()
                continue

            ic, piece, lead = interrupters[(r * len(prepared) + i) % len(interrupters)]
            trace.meta["interrupter"] = ic.id
            live = EndOfTurnDetector(scorer, threshold=args.vad_threshold, hangover_ms=args.hangover_ms)
            live.reset()
            t0 = time.perf_counter_ns()
            trace.mark(tr.BARGE_IN_ONSET, t0 + int(lead / SAMPLE_RATE * 1e9))
            next_trace = None
            detected = False
            for k, f in enumerate(frames(np.concatenate([piece, np.zeros(SAMPLE_RATE, dtype=np.float32)]))):
                # A microphone delivers a frame only once all of it has been spoken.
                ready_ns = t0 + int((k + 1) * FRAME / SAMPLE_RATE * 1e9)
                wait = (ready_ns - time.perf_counter_ns()) / 1e9
                if wait > 0:
                    await asyncio.sleep(wait)
                ev = live.feed(f)
                if ev is None:
                    continue
                if ev.kind == "speech_start" and not detected:
                    detected = True
                    await engine.on_speech_start()
                elif ev.kind == "turn_end" and detected:
                    n = min(ev.sample, len(piece))
                    next_clip = AudioClip(pcm=f32_to_pcm16(piece[:n]), clip_id=ic.id, reference_text=ic.text)
                    next_trace = await engine.on_turn_end(next_clip)
                    break
            if not detected:
                counts["vad_missed"] += 1
                trace.meta["bargein"] = "vad_missed"
                await engine.shutdown()
                await sink.stop()
                continue
            if tr.BARGE_IN_DETECTED not in trace.marks_ns:
                # The reply ended (and its audio ran out) just before VAD fired: nothing to interrupt.
                counts["finished_before_interrupt"] += 1
                trace.meta["bargein"] = "finished_before_detect"
                await engine.shutdown()
                await sink.stop()
                continue
            counts["interrupted"] += 1
            if trace.meta.get("cut_during_playback"):
                counts["cut_during_playback"] += 1
            trace.meta["bargein"] = "interrupted"
            if next_trace is not None:
                next_trace.meta["after_barge_in"] = True
                next_task = engine.current_task
                await _until(lambda: tr.FIRST_OUTPUT in next_trace.marks_ns or next_task.done())
                next_trace.meta["transcript_ok"] = testset.normalize(next_trace.meta.get("transcript", "")) == testset.normalize(ic.text)
            await engine.shutdown()
            await sink.stop()
        await engine.shutdown()
        files.append(tracer.write_jsonl(out / f"run_{r:02d}.jsonl"))
        print(f"run {r + 1}/{args.runs} done")

    traces = tr.read_jsonl(files)
    summary = stats.summarize(traces)
    summary["bargein_counts"] = counts
    summary["stages_config"] = stage_meta(args)
    summary["stages_config"]["llm"]["server_model_id"] = model_id
    summary["stages_config"]["sink"] = "buffered"
    summary["testset"] = {"version": ts.version, "manifest_sha256": ts.manifest_sha256, "clips": len(ts.clips)}
    summary["interrupters"] = {"version": inter_ts.version, "manifest_sha256": inter_ts.manifest_sha256, "clips": len(inter_ts.clips)}
    summary["interrupt_after_ms_range"] = list(args.after_ms)
    summary["engine_config"] = engine_config_meta(config)
    if hasattr(llm, "aclose"):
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
    engine = Engine(stt, llm, tts, sink, tracer, engine_config(args))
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
