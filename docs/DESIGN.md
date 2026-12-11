# Design

Status: milestone 1. Sections marked *(planned)* are filled in as milestones land.

## Goals

1. Respond fast enough to feel like a person: target TTFO under 500 ms at p95.
2. Full duplex: the user can interrupt at any moment and the system goes quiet
   quickly and cleanly.
3. Every stage swappable, every stage measured.

Non-goals: building the best assistant, multilingual support, production
hosting.

## Pipeline

```
 mic / test clip
      │ audio frames
      ▼
  ┌────────┐ speech start (barge-in signal)
  │  VAD   │──────────────────────────────┐
  │ + end- │ end of turn + clip            │
  │ of-turn│───────────┐                   │
  └────────┘           ▼                   ▼
                ┌────────────────────────────────┐
                │ Engine (asyncio, state machine)│
                │  turn task:                    │
                │   STT ─▶ LLM tokens ─▶ chunker │
                │            (producer task)     │
                │                 │ phrases      │
                │                 ▼ queue        │
                │           TTS ─▶ output sink   │
                └────────────────────────────────┘
```

- **Engine** (`src/rtlab/engine/engine.py`) receives two events from the audio
  side: `on_speech_start()` and `on_turn_end(clip)`. It never reads audio
  devices itself, which is what makes it testable with fake stages.
- **Per turn** it starts one asyncio task. Inside, a *producer* task turns LLM
  tokens into phrases and puts them on a queue; the turn task takes phrases
  off the queue and speaks them. So the LLM keeps generating sentence 2 while
  sentence 1 is being synthesized and played.
- **Stages** implement small Protocols in `src/rtlab/stages/base.py`
  (`STT.transcribe`, `LLM.stream`, `TTS.stream`, `OutputSink.play/stop`).
  Swapping llama.cpp for vLLM means one new adapter class.

## Turn-taking state machine

States: `LISTENING`, `USER_SPEAKING`, `THINKING`, `SPEAKING`, `INTERRUPTED`.
Allowed transitions are listed in `src/rtlab/engine/states.py`; any other
transition raises, so a logic bug fails tests loudly instead of leaving the
system in a weird state.

**Barge-in** (speech start while `THINKING` or `SPEAKING`):

1. mark `barge_in_detected` on the turn's trace;
2. cancel the turn task, which cancels the producer task and therefore the LLM
   stream (`CancelledError` propagates into the model adapter, which must stop
   generating; for an HTTP server that means closing the stream);
3. `sink.stop()` drops queued audio;
4. mark `barge_in_silenced`. Interruption reaction time is the gap between 2 and 4;
5. add only the phrases the user actually heard to the conversation history,
   tagged `[interrupted]`, so the next answer has honest context.

A new `on_turn_end` without a preceding speech start is treated as a barge-in
too, so the engine can't end up running two turns at once.

**Measuring reaction time honestly** *(planned, M3)*: in milestone 1 the fake
sink stops instantly, so the measured reaction time is only the engine's
cancellation overhead. With real audio, the user-perceived number also
includes VAD detection delay and audio-device buffer flush. The scripted
barge-in clips will have a known speech onset, so we will report both the
engine number and the onset-to-silence number.

## Tracing

`src/rtlab/tracing.py`. One `TurnTrace` per turn, with monotonic nanosecond
marks. `mark()` is first-write-wins, so streaming stages can call it on every
chunk. Waterfall marks:

| Mark | Meaning |
|------|---------|
| `vad_end` | system decided the user finished (time zero) |
| `stt_final` | final transcript available |
| `llm_first_token` | first token from the LLM |
| `tts_first_audio` | first audio chunk from TTS |
| `video_first_frame` | first face frame *(planned, M7)* |
| `first_output` | first output handed to the speaker / screen |

TTFO = `first_output - vad_end`. Traces are written as JSONL, one line per turn,
one file per run.

## Statistics and the regression gate

`src/rtlab/stats.py` and `src/rtlab/gate.py`, both standard library only.

- Percentiles use linear interpolation (numpy's default).
- Each run's p95 is computed separately; the gate compares the **median of
  per-run p95s** so one noisy run can't decide the outcome.
- Noise band = max(10 ms, 5% of baseline, 2 x stdev of baseline per-run p95).
  These defaults are a starting point; once we have real repeated runs we will
  check them against the observed spread and adjust, and record why.
- Fewer than 3 runs on either side is an error, not a pass.

CI runs the tests on every push. Once real results are committed
(`results/baselines/` and `results/latest/`), CI also runs the gate on them.
CI machines don't run the models: benchmarks run on the laptop or a pod and
their summaries are committed, which keeps CI free and the numbers traceable.

## Benchmark procedure (`rtlab bench`)

1. Load `testset/manifest.json` and verify every clip's SHA-256.
2. Run Silero VAD over each clip once to find where the turn ends; the audio
   up to that point is the user's turn. The hangover (silence needed to end a
   turn) is recorded as its own number, since it happens before TTFO starts.
3. Load models, then run `--warmup` turns that are not recorded.
4. For each of `--runs` runs, play every clip as a fresh one-turn conversation
   through the engine with real STT, LLM and TTS. Output playback is simulated
   in real time so later phrases are generated while earlier ones play.
5. Write one JSONL per run plus `summary.json` (stats, WER, TTS real-time
   factor, model and machine settings, test-set version and manifest hash,
   command and git commit).

LLM settings for comparability: temperature 0, fixed seed, `max_tokens` 150,
prompt caching off until v4. llama-server's own timing block is stored per
turn so prefill and decode time can be split out later.

## Latency budget *(planned, M3)*

Target vs. actual per stage, filled from real runs only.

| Stage | Target (p95) | Actual laptop | Actual 4090 | Actual H100 |
|-------|-------------|---------------|-------------|-------------|
| end-of-turn detection | TBD | | | |
| STT final | TBD | | | |
| LLM first token | TBD | | | |
| TTS first audio | TBD | | | |
| output start | TBD | | | |
| **TTFO** | **500 ms** | | | |
