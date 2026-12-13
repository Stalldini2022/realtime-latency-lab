# Milestone plan

Goal: a real-time voice conversation pipeline that responds in **under 500 ms
from the end of the user's speech to the first audible output (TTFO)**, with
every claim backed by a reproducible run.

Each milestone is sized for one weekend. Each one ends with something that runs,
tests that pass, and a learning-guide chapter. Numbers enter the README only
when they come from a real run with its command recorded.

| # | Weekend | Where | Staircase step | Done when |
|---|---------|-------|----------------|-----------|
| 1 | Measurement backbone | Laptop | none (fake stages) | Tracer, asyncio engine with barge-in, p50/p95/p99 stats, regression gate, state-machine tests, CI all work. **Status: built.** |
| 2 | Real local pipeline + test set | Laptop | **v0** naive sequential | Versioned test clips (manifest with SHA-256 + reference transcripts). Silero VAD, faster-whisper (CPU int8), llama.cpp server (Vulkan) with a small instruct model, Kokoro TTS. WER per clip. v0 measured with 5 repeats. **Status: code built; run steps in [WEEKEND_RUN.md](WEEKEND_RUN.md).** |
| 3 | Split and shrink the biggest stage | Laptop | **v1**, **v2** (done in weekend 1), **v2a**, **v2b** | Driven by weekend-1 data ([WEEKEND_2.md](WEEKEND_2.md)): split "first phrase ready" from TTS synthesis; speakable text (v2a); capped first phrase (v2b); CPU thread budget; STT size vs WER; prompt-cache preview in conversation mode; staircase and stage charts; baselines committed. **Status: done** (results in `results/`). |
| 4 | Quality guardrails + quantization | Laptop | **v3** | LLM-as-judge (ported from llm-cost-optimizer) on a fixed prompt set; Q4_K_M / Q5_K_M / Q8_0 / F16 compared on speed and judged quality; shorter spoken answers via system prompt (judged); scripted barge-in clips for onset-to-silence reaction time. Also: weekend 2's winners as the v2c defaults, prompt-cache fix for long conversations, second-phrase cap (v2d). **Status: code built; run steps in [WEEKEND_3.md](WEEKEND_3.md).** |
| 5 | First GPU weekend | RTX 4090 pod | **v4**, **v5** | Prefix caching for the system prompt; quick acknowledgment while the full answer generates (with judge check that it doesn't hurt quality). GPU memory recorded. First cost per conversation-minute. |
| 6 | Serving and concurrency | 4090 dev, then H100 for final runs | **v6**, **v7** | llama.cpp vs vLLM vs SGLang on the same model and test set. Load test: N simultaneous conversations, p95 TTFO vs N, cost per minute at each load level. |
| 7 | Web viewer + optional face | Laptop (+ 4090 if face) | video stage | Small web page that plays a conversation with the live waterfall beside it. Optional talking-head stage if a model with a usable license is found at that time (licenses checked then, not now). |
| 8 | Write-up | Laptop | none | README with headline results first, DESIGN.md, latency budget table (target vs actual), launch-readiness checklist, blog post with waterfall and staircase charts. |

Milestones 5 to 7 can shift. If a weekend overruns, the rule is to finish
measuring the current step before starting the next one.

## How measurements stay honest

- **Fixed test set.** Clips live in `testset/` with a manifest
  (`testset/manifest.json`) listing each file's SHA-256, duration, and reference
  transcript. The manifest has a version; results record which version they used.
- **Repeats, never one run.** Every configuration runs at least 5 times. Reports
  show per-run p95 plus the spread across runs, and a bootstrap confidence
  interval. The gate refuses to compare fewer than 3 runs.
- **Same place, same conditions.** GPU benchmarks run the whole pipeline on the
  pod with recorded clips, so laptop-to-pod network time doesn't pollute the
  stage numbers. Network round trip is measured separately and reported as its
  own line.
- **Every number has a command.** Each `summary.json` stores the exact command,
  git commit, platform, and timestamp. README numbers link to that file.
- **Synthetic stays synthetic.** `rtlab dryrun` uses fake stages that sleep. Its
  output is labelled SYNTHETIC and never goes in the README.

## Rent vs. run locally

**Laptop (free):** all engine work and tests, VAD, the test set, STT on CPU
(int8), the LLM through llama.cpp's Vulkan backend on the Radeon iGPU, Kokoro TTS
on CPU, quantization comparisons, the web viewer, and the write-up. That is
milestones 1 to 4, 7 and 8. The laptop can't run vLLM or SGLang (they need
NVIDIA/CUDA here) and can't give numbers that transfer to a data-center GPU, so
local numbers are labelled "laptop" and never mixed with GPU numbers.

**RTX 4090 pod:** development of GPU paths (CUDA faster-whisper, vLLM/SGLang
setup, prefix caching, early response, talking head). Cheap enough to leave
running for a working session, but always stop it at the end.

**H100 pod:** only for final, scripted benchmark runs in milestone 6, after
everything is debugged on the 4090. Start it, run the script, copy results,
stop it.

### Budget (about $300)

Prices below are RunPod's listed on-demand prices, read from
[runpod.io/pricing](https://www.runpod.io/pricing) on 2026-12-11. They change,
so check before renting. These are prices, not measurements.

| GPU | Listed $/hr | Planned hours | Planned cost |
|-----|-------------|---------------|--------------|
| RTX 4090 | 0.89 | 50 (M5, M6 dev, M7 face) | ~$45 |
| H100 PCIe | 2.89 | 25 (M6 final runs) | ~$72 |
| H100 SXM (if needed for vLLM/SGLang comparison) | 4.39 | 10 | ~$44 |
| Network volume / storage for model weights | varies | weeks | ~$10-20 |
| **Planned total** | | | **~$170-180** |
| **Reserve** (reruns, mistakes, a pod left on overnight) | | | **~$120** |

Spend rules:
1. Set a spend alert / prepaid balance on the provider so the budget is a hard cap.
2. Download model weights once to a network volume so you don't pay GPU time to re-download.
3. Every GPU session ends with **stop the pod** (and terminate it if you won't
   need its disk). I'll remind you at the end of every GPU step.
4. Log every session in `docs/spend_log.md` (date, GPU, hours, $). That log is
   also the source for the "what did this cost" line on each staircase step.

## Cost per conversation-minute (the FinOps tie-in)

    cost per conversation-minute = (GPU $/hr) / (60 * conversations served at once while p95 TTFO <= target)

Milestone 6 (v7) measures the denominator at several load levels, so the
result is a curve: cost per minute vs. latency, not one number.
