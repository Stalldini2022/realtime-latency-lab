# realtime-latency-lab

An open-source, real-time voice conversation pipeline (VAD → streaming
speech-to-text → small open LLM → streaming text-to-speech, with barge-in),
built to be **measured**: every stage is timestamped per turn, results are
reported as p50/p95/p99 over repeated runs on a fixed test set, and a CI gate
fails when p95 time-to-first-output regresses.

Target: **under 500 ms from the end of the user's speech to the first audible
response** (TTFO), at p95.

## Results

No results yet. This section will only ever contain numbers from real runs,
each linked to its `summary.json` (which records the exact command, git
commit, hardware, and timestamp). See [docs/PLAN.md](docs/PLAN.md) for the
milestones.

## Status

| Milestone | Status |
|-----------|--------|
| 1. Measurement backbone (tracing, asyncio engine with barge-in, stats, regression gate, tests) | done |
| 2. Real local pipeline + versioned test set (v0) | next |
| 3-8 | see [docs/PLAN.md](docs/PLAN.md) |

## Quick start (Windows, PowerShell)

Requires Python 3.11 or newer.

```powershell
git clone https://github.com/Stalldini2022/realtime-latency-lab.git
cd realtime-latency-lab
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
```

If PowerShell refuses to run `Activate.ps1`, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use
`.\.venv\Scripts\activate.bat` from `cmd`.

Try the engine with fake stages (prints a SYNTHETIC report; these numbers are
plumbing checks, not benchmarks):

```powershell
rtlab dryrun --config v0 --runs 5
rtlab dryrun --config v2 --runs 5
rtlab gate --baseline results\synthetic\v0\summary.json --candidate results\synthetic\v2\summary.json
rtlab report "results\synthetic\v2\run_*.jsonl"
```

## Repository layout

```
src/rtlab/
  tracing.py        per-turn timestamps, waterfall, JSONL output
  stats.py          percentiles, bootstrap CI, run summaries
  gate.py           p95 TTFO regression gate
  chunking.py       LLM tokens -> phrases (full / sentence / clause)
  engine/           asyncio engine + turn-taking state machine
  stages/           stage interfaces + fake stages (real ones arrive in M2)
  cli.py            `rtlab` command
tests/              state machine, tracing, stats, gate, chunking
docs/
  PLAN.md           milestones, rent vs local, budget
  MODELS.md         model choices and licenses (with dates checked)
  DESIGN.md         architecture, state machine, measurement method
  LEARNING_GUIDE.md plain-language explanations with small examples
```

## Models and licenses

Only permissively licensed models are used. Details, sources and the date each
license was checked are in [docs/MODELS.md](docs/MODELS.md).

| Stage | Model / library | License |
|-------|-----------------|---------|
| VAD | Silero VAD | MIT |
| STT | faster-whisper; Whisper / distil-whisper weights | MIT |
| LLM | Qwen3-4B-Instruct-2507 | Apache-2.0 |
| TTS | Kokoro-82M, misaki | Apache-2.0 |
| Serving | llama.cpp (MIT), vLLM (Apache-2.0), SGLang (Apache-2.0) | |

## Secrets

Nothing secret is stored in this repo. Anything that needs a key (for example
the LLM-as-judge in milestone 4) reads it from an environment variable. See
`.env.example` for the variable names. In PowerShell for the current session:

```powershell
$env:JUDGE_API_KEY = "..."
```

## Limits (kept honest as the project grows)

- Milestone 1 uses fake stages only. No real model has been measured yet.
- Laptop numbers (AMD iGPU via Vulkan, CPU STT/TTS) and rented-GPU numbers are
  reported separately and never mixed.

## About

A personal portfolio project. It is inspired by a publicly discussed
engineering problem (making voice AI respond at human conversational speed).
It is not affiliated with, endorsed by, or a clone of any company or product.

License: MIT (see [LICENSE](LICENSE)).
