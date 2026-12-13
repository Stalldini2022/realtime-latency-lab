# realtime-latency-lab

Open-source, full-duplex voice AI pipeline (VAD → streaming ASR → LLM → TTS)
instrumented end to end, profiled and optimized toward sub-500 ms response
latency, with reproducible benchmarks.

**The question this project answers:** how fast can an all-open-source voice
assistant respond, where does the time actually go, and what does each
optimization buy (and cost)?

**Target:** p95 **time to first output (TTFO) under 500 ms**, measured from
the moment the user stops speaking to the first audible response.

---

## Results

All numbers below come from real runs. Each one links to the `summary.json`
that produced it, which records the exact command, git commit, hardware and
timestamp.

### Laptop, steps v0 to v2 (test set v1: 20 clips, 5 runs per step)

All stages run on one laptop: an AMD Ryzen AI Max+ 388 with 32 GB of memory,
Windows 11. The LLM (Qwen3-4B-Instruct-2507 Q4_K_M) runs on llama.cpp with the
Vulkan backend on the integrated GPU. faster-whisper `base.en` (int8) and
Kokoro-82M run on the CPU.

| Step | TTFO p50 | TTFO p95 | Source |
|------|----------|----------|--------|
| v0 sequential | 11.1 s | 17.8 s | [summary](results/latest/laptop-v0/summary.json) |
| v1 streaming, TTS per sentence | 2.8 s | 9.0 s | [summary](results/latest/laptop-v1/summary.json) |
| v2 TTS starts on first clause | 2.3 s | 4.4 s | [summary](results/latest/laptop-v2/summary.json) |

![TTFO by step](docs/img/staircase.png)
![Median time per stage](docs/img/stages.png)

The laptop is still far from the 500 ms target. The biggest single stage is
the time from the LLM's first token to the first TTS audio. Weekend 2 split
that stage and worked on it ([docs/WEEKEND_2.md](docs/WEEKEND_2.md)); weekend 3
adds quality checks, quantization and barge-in measurement
([docs/WEEKEND_3.md](docs/WEEKEND_3.md)).

Reproduce: `rtlab bench --config v2 --runs 5 --out results/latest/laptop-v2`
(full setup in [docs/WEEKEND_RUN.md](docs/WEEKEND_RUN.md)).

---

## How it works

```
 microphone / recorded test clip
        │
        ▼
 ┌──────────────┐  speech start ─────────────────────────────┐ (barge-in)
 │ VAD +        │                                            │
 │ end-of-turn  │  turn end + audio ──┐                      │
 └──────────────┘                     ▼                      ▼
                     ┌────────────────────────────────────────────┐
                     │ asyncio engine: turn-taking state machine  │
                     │                                            │
                     │  STT ──▶ LLM tokens ──▶ phrase chunker     │
                     │                            │ (streams)     │
                     │                            ▼               │
                     │                    TTS ──▶ audio output    │
                     └────────────────────────────────────────────┘
                         every stage timestamped per turn
```

| Stage | Default | Role |
|-------|---------|------|
| 1. Audio in | Silero VAD | Detects speech start (and barge-in) and end of turn |
| 2. Speech-to-text | faster-whisper | Final transcript of the user's turn |
| 3. LLM | Qwen3-4B-Instruct-2507 via llama.cpp | Streams reply tokens |
| 4. Text-to-speech | Kokoro-82M | Speaks each phrase as soon as it is complete |
| 5. Talking face (optional) | to be chosen | Lip-synced video driven by the audio |
| 6. Full duplex | engine | User can interrupt; in-flight work is cancelled and output silenced |

Every stage sits behind a small interface (`src/rtlab/stages/base.py`), so
any of them can be swapped (for example llama.cpp → vLLM) without touching
the engine.

**Barge-in.** When the user starts speaking while the system is thinking or
talking, the engine cancels the LLM stream and TTS work, silences the output,
records how long that took, and keeps only the words the user actually heard
in the conversation history.

---

## Measurement method

Measurement is the core of the project.

- **Per-turn tracing.** Each turn records monotonic timestamps:
  `end of user speech → STT final → LLM first token → TTS first audio → first output`.
  These produce the waterfall and per-stage p50/p95/p99.
- **Fixed, versioned test set.** Recorded clips with a manifest of SHA-256
  checksums and reference transcripts, so every run uses identical input.
- **Repeated runs, never one.** Each configuration runs at least 5 times.
  Reports show per-run p95, the spread between runs, and a bootstrap
  confidence interval.
- **Quality guardrails.** Word error rate for speech-to-text, and an
  LLM-as-judge check that speed optimizations don't silently degrade answers.
- **Regression gate.** CI fails if p95 TTFO gets worse by more than the
  measured noise band (the median of per-run p95s is compared, and fewer than
  3 runs is an error, not a pass).
- **Honest labels.** Laptop and rented-GPU results are never mixed. The
  `dryrun` mode uses fake stages and prints SYNTHETIC on every report.

Metrics tracked: TTFO, p50/p95/p99 per stage, TTS real-time factor,
interruption reaction time, GPU memory, and cost per conversation-minute.

### Optimization staircase

One change at a time, measured before and after:

| Step | Change |
|------|--------|
| v0 | Naive sequential pipeline (each stage waits for the previous one to finish) |
| v1 | Streaming between every stage, TTS per sentence |
| v2 | TTS starts on the first clause |
| v3 | LLM quantization (speed and quality compared) |
| v4 | Prefix (KV) caching of the system prompt |
| v5 | Early response: quick acknowledgment while the full answer generates |
| v6 | Serving framework comparison: llama.cpp vs vLLM vs SGLang |
| v7 | Concurrency: many simultaneous conversations, batching vs latency, cost per minute |

---

## Run it

### Requirements

- Windows 10/11 (the commands below use PowerShell), macOS or Linux
- Python 3.12 (3.11 also works for the engine and tests; the speech libraries don't support 3.13 everywhere yet)
- No GPU needed for the engine, tests and dry runs

### Install and test (PowerShell)

```powershell
git clone https://github.com/Stalldini2022/realtime-latency-lab.git
cd realtime-latency-lab
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
```

If PowerShell blocks `Activate.ps1`, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

### Dry run (fake stages)

Exercises the engine, tracing, reports and gate without any models. Output is
labelled SYNTHETIC; these are plumbing checks, not benchmarks.

```powershell
rtlab dryrun --config v0 --runs 5
rtlab dryrun --config v2 --runs 5
rtlab report "results\synthetic\v2\run_*.jsonl"
rtlab gate --baseline results\synthetic\v0\summary.json --candidate results\synthetic\v2\summary.json
```

Running with real models on one or two laptops is described in
[docs/WEEKEND_RUN.md](docs/WEEKEND_RUN.md).

---

## Status

| Milestone | Status |
|-----------|--------|
| 1. Measurement backbone: tracing, asyncio engine with barge-in, stats, regression gate, state-machine tests, CI | done |
| 2. Real local pipeline and versioned test set (v0), plus v1 and v2 on the laptop | done |
| 3. Split and shrink the biggest stage on the laptop (v2a, v2b, threads, STT size, prompt-cache preview), charts | done |
| 4. Quality guardrails (LLM judge), quantization (v3), shorter spoken answers, barge-in clips | code built; run steps in [docs/WEEKEND_3.md](docs/WEEKEND_3.md) |
| 5. GPU: prefix caching and early response (v4, v5) | planned |
| 6. Serving frameworks and concurrency (v6, v7) | planned |
| 7. Web waterfall viewer, optional talking face | planned |
| 8. Write-up | planned |

Full plan, hardware split and budget: [docs/PLAN.md](docs/PLAN.md).

---

## Repository layout

```
src/rtlab/
  engine/          asyncio engine and turn-taking state machine
  stages/          stage interfaces, fake stages, real model adapters
  audio/           VAD / end-of-turn, audio files and devices
  tracing.py       per-turn timestamps, waterfall, JSONL output
  stats.py         percentiles, bootstrap confidence intervals, summaries
  gate.py          p95 TTFO regression gate
  chunking.py      LLM tokens → phrases (full / sentence / clause)
  cli.py           the `rtlab` command
tests/             state machine, barge-in, cancellation, stats, gate
testset/           versioned test clips and manifest
results/           committed summaries of real runs
docs/
  PLAN.md          milestones, rent vs local, budget
  DESIGN.md        architecture and measurement design
  MODELS.md        model choices and licenses, with dates checked
  LEARNING_GUIDE.md  plain-language explanations with small examples
```

---

## Models and licenses

Only permissively licensed models and libraries are used. Sources and the
date each license was checked are in [docs/MODELS.md](docs/MODELS.md).

| Stage | Model / library | License |
|-------|-----------------|---------|
| VAD | Silero VAD | MIT |
| Speech-to-text | faster-whisper; Whisper and distil-whisper weights | MIT |
| LLM | Qwen3-4B-Instruct-2507 | Apache-2.0 |
| Text-to-speech | Kokoro-82M, misaki | Apache-2.0 |
| Serving | llama.cpp (MIT), vLLM (Apache-2.0), SGLang (Apache-2.0) | |

Kokoro's optional espeak-ng fallback is GPL-3.0 and is disabled by default.

## Secrets

No keys or secrets are stored in this repository. Anything that needs a key
(for example the LLM judge) reads it from an environment variable; names are
listed in `.env.example`.

## Known limits

- Laptop results so far cover a single machine and one test set of 20 clips recorded by one speaker.
- Laptop results (AMD integrated GPU via Vulkan, CPU speech models) are not
  comparable to data-center GPU results and are reported separately.
- See [docs/DESIGN.md](docs/DESIGN.md) for what each metric does and does not
  include.

## About

A personal portfolio project, inspired by a publicly discussed engineering
problem: making voice AI respond at human conversational speed. It is not
affiliated with, endorsed by, or a copy of any company or product.

## License

MIT. See [LICENSE](LICENSE).
