# Learning guide

Plain-language explanations of the ideas this project is built on. Each
section has a tiny Python example you can paste into a file and run with
`python example.py`. No models or GPU needed. Sections grow as milestones
land; the milestone that uses each idea is noted.

Contents: [VAD](#1-voice-activity-detection-vad) ·
[Streaming](#2-streaming) · [TTFO](#3-ttfo-and-percentiles) ·
[Barge-in](#4-barge-in-and-cancellation) ·
[Real-time factor](#5-real-time-factor-rtf) · [KV cache](#6-kv-cache-and-prefix-caching) ·
[Quantization](#7-quantization) · [Batching](#8-batching)

---

## 1. Voice activity detection (VAD)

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

## 2. Streaming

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

## 3. TTFO and percentiles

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

## 4. Barge-in and cancellation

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

## 5. Real-time factor (RTF)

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

## 6. KV cache and prefix caching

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

**The catch: the prefix must be identical from the very first token.**
Weekend 2 found this the hard way. A conversation's prompt is
`system prompt + history + new message`. Once the history is full and the
oldest message is dropped, the start of the prompt changes, and everything
after the system prompt has to be prefilled again: about 1,000 tokens and
700 ms on the laptop, every turn. Dropping the oldest *half* at once ("block
trimming", v2c) keeps the start fixed for several turns. A second catch: a
server with several "slots" keeps several caches, and a request can land in
the wrong one. One user, one slot (`llama-server -np 1`).

```python
def reusable(prev: list[str], cur: list[str]) -> int:
    """How many leading messages two prompts share (only those can be reused)."""
    n = 0
    for a, b in zip(prev, cur):
        if a != b:
            break
        n += 1
    return n

sliding = [["sys", "u1", "a1", "u2"], ["sys", "a1", "u2", "a2", "u3"]]  # oldest dropped
block = [["sys", "u3", "a3", "u4"], ["sys", "u3", "a3", "u4", "a4", "u5"]]  # start unchanged
print("sliding reuses", reusable(*sliding), "message(s); block reuses", reusable(*block))
```

---

## 7. Quantization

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

## 7b. LLM-as-judge

*Milestone 4.*

**What it is.** Asking a stronger model to grade answers, because nobody has
time to read hundreds of replies after every change. Two styles:

- **Single score:** "rate this answer 1 to 10". Easy to average, but scores
  drift between judges, and small differences drown in noise.
- **Pairwise:** "which of these two answers is better?". Better for the
  question we actually ask ("did this change make answers worse?"). Judges
  tend to prefer whichever answer comes *first*, so ask twice with the order
  swapped and only count a win if both orders agree.

**How to read a pairwise result.** Count wins for A, wins for B, ties. A **sign
test** asks: if A and B were equally good, how often would a coin give a
split this uneven? Below 5% (p < 0.05) counts as a real difference. With 40
prompts, only fairly big differences are detectable. "No clear difference"
means "not worse by much", not "identical".

```python
from math import comb

def sign_test_p(a_wins: int, b_wins: int) -> float:
    n, k = a_wins + b_wins, min(a_wins, b_wins)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)

for a, b in [(6, 4), (12, 3), (20, 5)]:
    print(f"A {a} vs B {b}: p = {sign_test_p(a, b):.3f}")
```

**The caveat.** A judge is a model with its own biases (length, style, its
own family's phrasing). Read the lowest-scored answers yourself, and keep the
judge model fixed across a comparison.

---

## 8. Batching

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
