# Realtime Latency Lab: Learning Guide

A guide to keep beside the work: foundations first, then each milestone, then field notes. Last updated 2026-12-11.

## How to use this guide

Keep this open beside the work: read Foundations once, read each phase before its weekend, and write in Field Notes while you run things. The guide has three parts.

1. **Foundations.** What the project is, why latency matters, and the ideas everything else rests on.
2. **Phases.** One block per milestone: what you build, what it teaches, and which numbers to record.
3. **Field Notes.** A template you copy for each session, plus a Weekend 1 entry ready to fill in.

This file has the same content as the editable Claude Docs copy, plus a Concept deep dives section with small runnable Python examples. Naming note: "Weekend 1" in your notes means your first real weekend of running things, which is milestone 2 in the plan (milestone 1, the measurement backbone, is already built).

## Foundations

### What we're building

Realtime Latency Lab is a voice assistant you can talk to, built only from open-source parts, that aims to answer in under 500 ms after you stop talking. The model quality is not the point. The point is the measurement and the engineering: knowing where every millisecond goes, and what each optimization buys and costs.

One turn of conversation passes through five stages:

1. **Audio in + VAD (Silero VAD).** Listens to the microphone and decides when you started and stopped talking.
2. **Speech-to-text, STT (faster-whisper).** Turns your audio into a transcript.
3. **LLM (Qwen3-4B-Instruct via llama.cpp).** Reads the transcript and streams back a reply, token by token.
4. **Text-to-speech, TTS (Kokoro-82M).** Turns each finished phrase of the reply into audio.
5. **Audio out.** Plays it. If you talk over it, the engine stops everything (barge-in).

An asyncio engine runs these stages, moves data between them, and stamps the time at each hand-off. Those timestamps are the raw material for every chart in the project.

### Why latency matters

People leave very short gaps between turns: a study of 10 languages found a mean gap of about 208 ms and a median of about 100 ms ([Stivers et al. 2009, PNAS](https://pmc.ncbi.nlm.nih.gov/articles/PMC2705608)). A voice assistant that takes 2 seconds feels broken, even if its answer is good. That is why the target is 500 ms: not quite human, but fast enough to feel like a conversation.

Latency is also a business number. The tricks that make one conversation fast (big GPUs, small batches) make each conversation more expensive. Inference teams constantly trade latency against cost per user, which is where your FinOps background fits: milestone 6 ends with a cost-per-conversation-minute curve.

### The one metric: TTFO

**Time to first output (TTFO)** is the time from the moment you stop speaking to the first sound the assistant makes. Its clock starts after the end-of-turn decision, so the silence the system waits through to decide you're done (the hangover, 400 ms by default) is reported separately, never hidden.

TTFO breaks into a chain of pieces. Here is a starting budget to measure yourself against. These are targets, not measurements; milestone 8 compares them with your real numbers.

| Piece of TTFO | What happens | Target budget (ms) |
| --- | --- | --- |
| STT final | Whisper finishes the transcript | 150 |
| LLM first token | Prefill the prompt, produce the first token | 150 |
| LLM to first clause | Generate enough words to speak | 75 |
| TTS first audio | Kokoro synthesizes the first chunk | 100 |
| Output | Audio reaches the speaker | 25 |
| **Total** |  | **500** |

### Key concepts in plain words

- **Streaming.** Pass each piece of work along the moment it's ready instead of waiting for the whole thing. You then wait for each stage's first piece, not its full run. This is the single biggest win in the project.
- **Percentiles (p50, p95, p99).** Sort every turn's TTFO. p50 is the middle turn; p95 means 1 turn in 20 is slower than this. Averages hide the slow turns users remember, so the target is on p95.
- **Noise and repeats.** The same run twice gives different numbers (thermals, background apps). Every config runs 5 times, and a change only counts if it's bigger than that wobble.
- **VAD and end of turn.** VAD says "speech or not" every \~30 ms. Because people pause mid-sentence, the system waits for a stretch of silence (the hangover) before it decides you're done. Too short interrupts you; too long feels slow.
- **Barge-in.** You talk while it's talking. Every in-flight job (LLM stream, TTS, queued audio) must stop fast. Reaction time is measured.
- **Prefill vs decode.** Before writing its first token, the LLM reads the whole prompt (prefill). Then it writes one token at a time (decode). Prefill drives first-token latency; decode speed drives how fast the rest comes.
- **KV cache and prefix caching.** The model's working memory of the prompt. If every turn starts with the same system prompt, keep that memory between requests so prefill only covers the new words.
- **Quantization.** Store weights in fewer bits (4 instead of 16). Smaller model, faster token generation, possible quality loss. Always measured on speed and quality together.
- **Real-time factor (RTF).** Time to generate audio divided by its length. Under 1.0 means playback never stutters.
- **Word error rate (WER).** The share of words STT got wrong against a reference transcript. The guardrail that stops you trading accuracy for speed without noticing.
- **Batching and concurrency.** Serving many conversations in one GPU step. Cheaper per user, but each user waits a bit longer. The curve between the two is the cost-latency tradeoff.
- **Regression gate.** An automatic check in CI that fails if p95 TTFO gets worse by more than the measured noise. It keeps wins from quietly slipping away.

### Rules that keep the numbers honest

- Same fixed test set every time (clips with checksums).
- At least 5 runs per config; never trust one run.
- Laptop numbers and rented-GPU numbers are never mixed.
- Every published number links to the `summary.json` that produced it, with its command and commit.
- Dry-run (fake stage) numbers are labelled SYNTHETIC and never published.

## Phases

The project climbs an optimization staircase, v0 to v7, one change at a time with a measurement before and after each step. Each milestone below is sized for one weekend. Rule from the plan: if a weekend overruns, finish measuring the current step before starting the next.

| # | Milestone | Where | Staircase step | Status |
| --- | --- | --- | --- | --- |
| 1 | Measurement backbone | Laptop | none (fake stages) | Built |
| 2 | Real local pipeline + test set | Laptop | v0 | Running now (Weekend 1) |
| 3 | Streaming + first clause | Laptop | v1, v2 | Planned |
| 4 | Quality guardrails + quantization | Laptop | v3 | Planned |
| 5 | First GPU weekend | RTX 4090 pod | v4, v5 | Planned |
| 6 | Serving and concurrency | 4090, then H100 | v6, v7 | Planned |
| 7 | Web viewer + optional face | Laptop (+4090) | video stage | Planned |
| 8 | Write-up | Laptop | none | Planned |

### Milestone 1: Measurement backbone

**What it is.** The skeleton: an asyncio engine with fake stages that just sleep, per-turn tracing, p50/p95/p99 stats, the regression gate, state-machine tests and CI. You can't optimize what you can't measure, so this came first.

**Concepts it teaches.** Async pipelines and cancellation (`task.cancel()` and `CancelledError`), turn-taking as a state machine (listening, thinking, speaking, interrupted), percentiles, bootstrap confidence intervals, and why CI gates compare against measured noise.

**What to measure.** Nothing real yet. `rtlab dryrun` output is SYNTHETIC: use it to check the plumbing and to learn to read a waterfall, never as a result.

### Milestone 2: Real local pipeline + test set (v0)

**What it is.** Swap the fake stages for real models on the laptop: Silero VAD, faster-whisper on CPU (int8), Qwen3-4B through llama.cpp on the Radeon iGPU (Vulkan), and Kokoro TTS. Record a fixed 20-clip test set. Run v0, the naive version where each stage waits for the previous one to finish completely.

**Concepts it teaches.** Why a fixed, checksummed test set matters; WER; what a GGUF file and `-ngl` (GPU layers) mean in llama.cpp; how CPU and iGPU share memory on one chip and slow each other down; the hangover tradeoff.

**What to measure.**

- p50/p95/p99 TTFO across 5 runs, and the spread between runs.
- Per-stage times from the waterfall: which stage is biggest?
- WER per clip, and TTS real-time factor.
- The end-of-turn hangover, reported on its own line.
- Your setup: power mode, charger in, apps open, whether `llama-server --list-devices` showed Vulkan.

**Expect.** v0 will be slow, likely well over a second. That is the point: it is the "before" picture every later step is compared against.

### Milestone 3: Streaming + first clause (v1, v2)

**What it is.** v1 streams between every stage and speaks each sentence as soon as it's complete. v2 starts speaking at the first clause (a comma or similar break) instead of a full sentence. Then commit the first real baseline and point the CI gate at it, and measure interruption reaction time with scripted barge-in clips.

**Concepts it teaches.** Streaming and time-to-first-piece, chunking (`src/rtlab/chunking.py`), the tradeoff between starting early and sounding natural, barge-in cancellation in practice, and reading before/after charts.

**What to measure.**

- p95 TTFO for v0, v1 and v2 side by side (the first three steps of the staircase chart).
- How the waterfall changes shape: which piece shrank?
- Barge-in reaction time (user starts speaking to output silent).
- Gate result when you rerun an unchanged config: it should PASS. If not, the noise band is a finding.
- By ear: does first-clause speech sound choppy?

### Milestone 4: Quality guardrails + quantization (v3)

**What it is.** Add an LLM-as-judge (ported from your llm-cost-optimizer project) that scores answers on a fixed prompt set. Then compare the same model at Q4\_K\_M, Q5\_K\_M, Q8\_0 and F16.

**Concepts it teaches.** Quantization and why fewer bits means faster decoding (token generation is limited by memory bandwidth), quality guardrails, and why a speed claim without a quality check is incomplete.

**What to measure.**

- LLM first-token time and tokens per second for each quantization.
- Model file size and memory used.
- Judge score for each, on the same prompts.
- Which level gives the best speed for an acceptable quality drop. Write down your threshold before you look at results.

### Milestone 5: First GPU weekend (v4, v5)

**What it is.** Rent an RTX 4090 pod. v4 turns on prefix caching so the system prompt's KV cache is reused between turns. v5 adds an early response: a quick acknowledgment while the full answer generates, checked with the judge so it doesn't hurt quality.

**Concepts it teaches.** KV cache and prefill, CUDA vs Vulkan, GPU memory as a budget, why laptop and GPU numbers can't be mixed, and cloud cost discipline (stop the pod).

**What to measure.**

- LLM first-token time with and without prefix caching.
- Perceived TTFO with early response, and judge scores with it on.
- GPU memory used.
- Pod hours and dollars in `docs/spend_log.md`, and the first cost per conversation-minute.

### Milestone 6: Serving and concurrency (v6, v7)

**What it is.** v6 runs the same model and test set on llama.cpp, vLLM and SGLang. v7 load-tests N simultaneous conversations and finds how many one GPU can serve while p95 TTFO stays under target. Debug on the 4090, run final scripted benchmarks on an H100.

**Concepts it teaches.** Serving frameworks, continuous batching, paged KV memory, throughput vs latency, queueing (latency rises sharply as a server nears full), and cost per conversation-minute.

**What to measure.**

- p95 TTFO for each framework at N = 1.
- p95 TTFO vs N for the best framework (a curve, not one number).
- Cost per conversation-minute at each load level: GPU $/hr divided by (60 × conversations served while p95 meets target).
- Exact pod hours used against the \~$300 budget.

### Milestone 7: Web viewer + optional face

**What it is.** A small web page that plays a recorded conversation with its live waterfall beside it. Optionally a lip-synced talking-head stage, only if a model with a usable license exists at that time.

**Concepts it teaches.** Presenting latency data so others get it at a glance, video real-time factor, and license due diligence.

**What to measure.** Video RTF and the extra latency the face adds, if you build it. License checked and dated in MODELS.md.

### Milestone 8: Write-up

**What it is.** README with headline results first, DESIGN.md, a latency budget table (target vs actual), a launch-readiness checklist, and a blog post with the waterfall and staircase charts.

**Concepts it teaches.** Telling a technical story with evidence, the skill inference interviews probe: "where does the time go and how do you know?"

**What to measure.** Nothing new. Every number in the write-up links to a real `summary.json`. Your field notes become the "what surprised me" section.

## Quick glossary

| Term | Plain meaning |
| --- | --- |
| Bootstrap CI | A range for p95 found by resampling your turns many times; tells you how sure the number is |
| End-of-turn hangover | Silence the system waits through before deciding you've finished talking (400 ms default) |
| F16 / Q8\_0 / Q5\_K\_M / Q4\_K\_M | Weight precisions in llama.cpp, from 16 bits down to about 4 bits per weight |
| GGUF | The model file format llama.cpp loads |
| `-ngl` | llama.cpp flag: how many model layers go on the GPU (99 means all) |
| Prefill | The LLM reading the whole prompt before its first token |
| Decode | The LLM writing its reply, one token at a time |
| Staircase | The v0 to v7 sequence of single, measured changes |
| Vulkan | The graphics API llama.cpp uses to run on your AMD Radeon iGPU (instead of CUDA) |
| Waterfall | A per-turn chart showing how long each stage took, in order |

Runnable Python examples for VAD, streaming, percentiles, barge-in, RTF, prefix caching, quantization and batching are in [Concept deep dives](#concept-deep-dives) below.

## Concept deep dives

Each concept below has a tiny Python example you can paste into a file and run with `python example.py`. No models or GPU needed.

### 1. Voice activity detection (VAD)

*Used from milestone 2.*

**What it is.** A small model that looks at short slices of audio (around 30
ms each) and says "speech" or "not speech" with a probability.

**Why it matters for latency.** The clock for TTFO starts when we *decide*
the user stopped talking. VAD alone can't know that: people pause mid-sentence.
So we wait for a stretch of silence, the **end-of-turn hangover**. Too short
and we interrupt people when they pause to think. Too long and every reply
feels slow, because that waiting time is pure latency the user feels (and it
happens *before* our TTFO clock even starts, so we will report it separately).

**Example.** A toy end-of-turn detector over per-frame speech probabilities:

```python
def end_of_turn(probs, frame_ms=30, threshold=0.5, hangover_ms=300):
    """Return the frame index where the turn ends, or None."""
    needed = hangover_ms // frame_ms   # silent frames in a row needed
    heard_speech, silent = False, 0
    for i, p in enumerate(probs):
        if p >= threshold:
            heard_speech, silent = True, 0
        elif heard_speech:
            silent += 1
            if silent >= needed:
                return i
    return None

probs = [0.1, 0.9, 0.95, 0.9, 0.2, 0.1, 0.8, 0.9] + [0.05] * 12
print(end_of_turn(probs))                    # short pause at frames 4-5 is ignored
print(end_of_turn(probs, hangover_ms=60))    # too eager: cuts in at the pause
```

---

### 2. Streaming

*Used everywhere; it is staircase steps v1 and v2.*

**What it is.** Passing work to the next stage piece by piece as soon as
each piece is ready, instead of waiting for the whole thing.

**Why it matters.** Without streaming, the user waits for the *sum* of every
stage's full duration. With streaming, they wait for roughly the sum of each
stage's time-to-first-piece. An LLM may take two seconds to write a whole
answer but only a fraction of that to write the first sentence.

**Example.** Same total work, very different wait before the first output:

```python
import asyncio, time

async def llm():
    for word in "Sure, here is a short answer for you.".split():
        await asyncio.sleep(0.1)          # pretend each word takes 100 ms
        yield word

async def sequential():
    t0 = time.perf_counter()
    words = [w async for w in llm()]      # wait for everything
    print(f"sequential: first output after {time.perf_counter() - t0:.2f} s")

async def streaming():
    t0 = time.perf_counter()
    async for w in llm():
        print(f"streaming: first output after {time.perf_counter() - t0:.2f} s")
        break

asyncio.run(sequential())
asyncio.run(streaming())
```

In this repo, `src/rtlab/chunking.py` decides *how big* each streamed piece is
for TTS: whole answer (v0), sentence (v1), or first clause (v2).

---

### 3. TTFO and percentiles

*Used from milestone 1.*

**TTFO (time to first output)** is the time from the end of the user's
speech to the first thing they hear or see. It is the number that decides
whether the conversation feels natural.

**Why percentiles, not averages.** If 18 replies take 300 ms and 2 take 3
seconds, the average (570 ms) looks merely "a bit slow" and hides the fact
that 1 turn in 10 is painfully slow, which is what the user remembers. **p50** is the typical turn, **p95** is "1 in 20 turns is
at least this slow", **p99** is "1 in 100". We target p95.

**Why repeated runs.** Two runs of the same thing give different numbers
(background processes, thermals, caches). So we run each configuration
several times and look at how much p95 moves between runs. A change only
counts as an improvement if it is bigger than that wobble.

```python
import statistics

def percentile(xs, q):
    xs = sorted(xs)
    pos = (len(xs) - 1) * q / 100
    lo, frac = int(pos), pos - int(pos)
    return xs[lo] if lo + 1 == len(xs) else xs[lo] + (xs[lo + 1] - xs[lo]) * frac

ttfo_ms = [300] * 18 + [3000] * 2
print("mean", statistics.fmean(ttfo_ms))
print("p50 ", percentile(ttfo_ms, 50))
print("p95 ", round(percentile(ttfo_ms, 95)))
```

The real implementation (with bootstrap confidence intervals) is in
`src/rtlab/stats.py`.

---

### 4. Barge-in and cancellation

*Used from milestone 1.*

**What it is.** The user starts talking while the system is still talking.
A good system stops right away, like a polite person would.

**Why it's tricky.** By the time the user interrupts, there is work in flight:
the LLM may still be generating, TTS may be synthesizing the next sentence,
and audio may be queued in the speaker buffer. All of it has to stop, or the
system keeps talking over the user, or wastes GPU time on words nobody will
hear (that is also a cost problem).

In asyncio, `task.cancel()` raises `CancelledError` inside the task at its next
`await`. Code can catch it to clean up (close an HTTP stream, free a GPU
slot) but must re-raise it.

```python
import asyncio

async def speak():
    try:
        for i in range(10):
            print("speaking chunk", i)
            await asyncio.sleep(0.1)
    except asyncio.CancelledError:
        print("cancelled: stopping generation, freeing resources")
        raise

async def main():
    task = asyncio.create_task(speak())
    await asyncio.sleep(0.35)       # user starts talking here
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        print("silent; listening again")

asyncio.run(main())
```

See `Engine._barge_in` in `src/rtlab/engine/engine.py` and the tests in
`tests/test_engine_state.py`.

---

### 5. Real-time factor (RTF)

*Used from milestone 2 (TTS) and 7 (video).*

**What it is.** Processing time divided by the length of the media produced.
If TTS takes 0.5 s to make 2 s of audio, RTF = 0.25.

**Why it matters.** RTF below 1 means the generator is faster than playback,
so once audio starts it never stutters. Above 1, playback catches up with
generation and you hear gaps. For streaming we care about two things
separately: the time to the *first* chunk (latency) and the steady-state RTF
after that (smoothness).

```python
def rtf(processing_s, audio_s):
    return processing_s / audio_s

for proc, audio in [(0.5, 2.0), (1.0, 1.0), (3.0, 2.0)]:
    r = rtf(proc, audio)
    print(f"RTF {r:.2f}:", "smooth" if r < 1 else "will stutter")
```

---

### 6. KV cache and prefix caching

*Staircase step v4, milestone 5.*

**What it is.** A transformer LLM turns every token of the prompt into
"keys" and "values" (KV) before it can write its first new token. That
up-front work is called **prefill**. The **KV cache** stores those results so
the model doesn't redo them for each new token.

**Prefix caching** goes one step further: every turn starts with the same
system prompt, so keep its KV around *between requests* and only prefill the
new part (the latest user message). Less prefill means a faster first token.

```python
import functools, time

@functools.lru_cache(maxsize=8)
def prefill(prefix: str):
    time.sleep(0.002 * len(prefix.split()))  # pretend cost grows with length
    return f"<kv for {len(prefix.split())} tokens>"

SYSTEM = "You are a helpful voice assistant. " * 40
for turn in ["hi", "what's the weather", "thanks"]:
    t0 = time.perf_counter()
    prefill(SYSTEM)           # cached after the first turn
    prefill(turn)             # the new part is always computed
    print(f"{turn!r}: {1000 * (time.perf_counter() - t0):.0f} ms")
```

---

### 7. Quantization

*Staircase step v3, milestone 4.*

**What it is.** Storing model weights with fewer bits: for example 4 bits
instead of 16. The model gets about 4x smaller.

**Why it can be faster.** Generating each token mostly means *reading all the
weights from memory*. Fewer bytes to read means more tokens per second,
especially on memory-bandwidth-limited hardware like a laptop.

**The cost.** Rounding weights loses information, so answers can get worse.
That's why v3 is measured on *speed and quality*, with the LLM-as-judge, not
speed alone.

```python
weights = [0.123, -0.456, 0.789, -0.012, 0.333]

def quantize(ws, bits):
    levels = 2 ** (bits - 1) - 1
    scale = max(abs(w) for w in ws) / levels
    q = [round(w / scale) for w in ws]          # small integers
    return [x * scale for x in q]               # what the model "sees"

for bits in (8, 4, 2):
    back = quantize(weights, bits)
    err = max(abs(a - b) for a, b in zip(weights, back))
    print(f"{bits}-bit max error {err:.4f}")
```

---

### 8. Batching

*Staircase step v7, milestone 6.*

**What it is.** Running several conversations' tokens through the GPU in the
same step. Since each step has to read all the weights anyway, serving 8
users in one step costs much less than 8 separate steps.

**The tradeoff.** Bigger batches mean more conversations per GPU (lower cost
per conversation-minute) but each step takes a bit longer, and new requests
may wait for a slot, so latency rises. v7 measures this curve and picks the
load level where p95 TTFO still meets the target.

```python
def step_ms(batch, base=20.0, per_seq=1.5):
    return base + per_seq * batch          # toy model of one decode step

gpu_dollars_per_hour = 2.00                 # placeholder, not a real quote
for batch in (1, 4, 16, 64):
    tok_per_s_per_user = 1000 / step_ms(batch)
    cost_per_user_hour = gpu_dollars_per_hour / batch
    print(f"batch {batch:>2}: {tok_per_s_per_user:5.1f} tok/s per user, "
          f"${cost_per_user_hour:.3f} per user-hour")
```

(The toy numbers above are made up to show the shape of the tradeoff. Real
ones come from the v7 load test.)

---

## Field Notes

Write an entry every session, newest at the bottom, while the details are fresh. Surprises and questions matter as much as numbers: they become the "what I learned" part of the write-up and good interview stories.

### Template (copy for each session)

```markdown
### YYYY-MM-DD · Milestone N · short title

Setup: machine, power mode, charger in?, apps closed?, GPU device shown
Test set version:
Git commit:

What I ran:
- command 1
- command 2

Numbers (from summary.json, not from memory):
| Config | Runs | p50 TTFO (ms) | p95 TTFO (ms) | p95 spread (ms) | Biggest stage | WER | TTS RTF |
| --- | --- | --- | --- | --- | --- | --- | --- |
|  |  |  |  |  |  |  |  |

Surprises:
-

Questions to follow up:
-

Cost (GPU sessions only): provider, GPU, hours, $
Next time:
-
```

### 2026-12-11 · Weekend 1 (Milestone 2) · First real laptop run

**Setup.** Ryzen AI Max+ laptop, Windows. Power mode: \_\_\_. Charger in: \_\_\_. Apps closed: \_\_\_. `llama-server --list-devices` showed: \_\_\_. Test set version: v1. Git commit: \_\_\_.

**What I ran** (from WEEKEND\_RUN.md):

- [ ] Install tools (Python 3.12, Git, llama.cpp): done before this entry
- [ ] Clone, `pip install -e ".[dev,local]"`, spaCy model, `pytest` passes
- [ ] Start `llama-server` with Qwen3-4B Q4\_K\_M
- [ ] Record the 20 test clips (`rtlab record`)
- [ ] Smoke test (`rtlab bench --config v0 --runs 1`)
- [ ] Real runs: v0, v1, v2 at 5 runs each
- [ ] Copy baselines, rerun v2 and gate it
- [ ] `rtlab talk --config v2`
- [ ] Commit and push baselines

**Numbers.**

| Config | Runs | p50 TTFO (ms) | p95 TTFO (ms) | p95 spread (ms) | Biggest stage | WER | TTS RTF |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v0 | 5 |  |  |  |  |  |  |
| v1 | 5 |  |  |  |  |  |  |
| v2 | 5 |  |  |  |  |  |  |
| v2 rerun | 5 |  |  |  |  |  |  |

Hangover (reported separately): \_\_\_ ms. Gate result on the v2 rerun: \_\_\_.

**Surprises.**

-

**Questions to follow up.**

-

**Things to look for this weekend.**

- Which stage dominates v0? Guess before you look, then compare.
- How much did v1 and v2 each cut p95 TTFO?
- Does first-clause speech (v2) sound choppy when you talk to it?
- With laptop speakers instead of a headset, does it interrupt itself?

**Next time.**

-
