# Weekend 3: quality guardrails, quantization, barge-in (laptop only)

Milestone 4 in [PLAN.md](PLAN.md). Staircase step **v3**.

## What weekend 2 showed

From `results/latest/` and `results/scratch/` (5 runs x 20 clips each, test set v1):

| Step | TTFO p50 | TTFO p95 | What changed |
|------|----------|----------|--------------|
| control v2 | 1588 ms | 3055 ms | nothing (checks day-to-day noise) |
| v2a | 1482 ms | 2941 ms | markdown and emoji removed before TTS |
| v2b | 1381 ms | 1793 ms | first phrase capped at 6 words |
| + 4/4 thread split | 955 ms | 1322 ms | Kokoro first audio 923 -> 489 ms |
| + `OMP_WAIT_POLICY=PASSIVE` | 893 ms | 1031 ms | idle threads stop spinning |
| + `tiny.en` STT | 760 ms | 1047 ms | STT 164 ms, WER 1.8% (base.en 3.6%) |
| conversation, no cache | 1545 ms | 1819 ms | history grows each turn |
| conversation, `--cache-prompt` | 1074 ms | 1621 ms | LLM first token p50 319 ms, but p95 782 ms |

Three things were left open, and this weekend picks them up:

1. **The prompt cache missed at p95.** I went through every turn of
   `results/scratch/conv-cache` (`rtlab cachereport results\scratch\conv-cache`
   prints the table). In run 0 the first 8 turns reuse the cache and process
   about 20 new tokens each (about 60 ms). From turn 8 on, *every* turn
   processes about 1,000 tokens (700 to 1,300 ms). That is your p95. There are two causes:
   - **History trimming.** The engine keeps the last 8 exchanges (16 messages).
     On turn 8 the history is full, so the oldest message is dropped, and from
     then on one more is dropped every turn. llama-server can only reuse the
     part of the prompt that is *identical from the start*, so if the
     beginning changes, everything after the system prompt is processed again.
     Fix: **block trimming** (new in v2c). When the history is full, drop the
     oldest half at once. The start of the prompt then stays the same for
     several turns, so you get one miss about every 4 turns instead of every turn.
   - **Several server slots (likely).** Recent llama-server builds open
     several "slots" by default, each with its own cache, and send each
     request to the slot whose cache looks most similar. Two clues point to this. After the
     trim, `cached` drops to 0, even though the system prompt at the start
     still matched. And in runs 2 to 4, turns 8 to 15 *hit* the cache, with up to
     991 tokens reused. Those were copies of the same conversation left in
     other slots by the *previous* run, which is a bench artifact a live user
     would never get. Fix: start llama-server with **`-np 1`** (one slot),
     which is also what a single-user voice assistant needs.
2. **The pause after the first phrase.** You heard it in live talk. The bench
   couldn't show it, for two reasons. Nothing measured gaps inside a reply.
   And the simulated speaker made TTS *wait* while each chunk "played", so in
   the bench the next phrase couldn't be synthesized ahead. Live mode
   doesn't work that way. This weekend adds a **playback clock** to the
   engine: every reply now reports the silent gap before each phrase. It also adds a
   **buffered** simulated speaker that behaves like live mode.
3. **Quality was never measured.** Every change so far was judged on speed
   alone. Before you shrink the model or shorten the answers, you need a way
   to tell whether the answers got worse.

## What's new in the code

| Thing | What it is |
|-------|-----------|
| `--config v2c` | v2b plus all of weekend 2's winners as **defaults**: `tiny.en`, 4/4 threads, `OMP_WAIT_POLICY=PASSIVE`, `--cache-prompt`, block history trimming, buffered speaker. No extra flags needed. Any flag you pass still wins (e.g. `--no-cache-prompt`). Older configs keep their old defaults so their baselines still reproduce. |
| `--config v2d` | v2c plus a cap on the **second** phrase (12 words, or a comma, whichever comes first). |
| `--config v3` | v2d plus a system prompt written for speech: "one to three short sentences, under about 40 words, unless asked for more". |
| Pause numbers | `rtlab bench` now prints "Pauses inside replies": the gap after the first phrase and the worst gap per reply. It also prints the share of replies with a gap of 150 ms or more, which is a chosen "noticeable" threshold, not a measured one. |
| Cache numbers | In conversation mode `rtlab bench` prints the share of prompt tokens reused and how many turns missed. `rtlab cachereport FOLDER` shows it turn by turn. |
| `rtlab answers` | Sends the 40 prompts in `testset/judge_prompts_v1.txt` to llama-server as text (no audio) and saves the replies plus LLM speed. About 3 minutes. |
| `rtlab judge` | LLM-as-judge, ported from llm-cost-optimizer: scores each reply 1 to 10. With `--pairwise A B` it shows the judge both replies to each prompt in **both orders** and reports wins, ties and a sign test. |
| `rtlab bargein` | Scripted interruptions: plays a recorded "wait, stop" into the live VAD while a reply is playing and measures **onset to silence**. |

## Rules for this weekend

Same as weekend 2. One change per step, 5 runs per step, compare with
`rtlab gate`, and write what you see in `docs/NOTES_weekend3.md` (template at
the bottom). Use the same setup every session: charger in, same power mode,
heavy apps closed. `rtlab gate` fails only when p95 TTFO got *worse* beyond
the noise band, so an improvement shows as PASS with lower numbers.

The judge costs a little money (step 4). Everything else is free.

## 0. Update and set up (15 minutes)

```powershell
cd $HOME\realtime-latency-lab
git pull
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,local,charts]"
pytest
```

All tests should pass. Then start llama-server in **Terminal 1** with one
change from weekend 2, `-np 1`:

```powershell
llama-server -hf lmstudio-community/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M -ngl 99 -c 4096 -np 1 --port 8080
```

`-np 1` means one slot, so there is one cache and every request uses it. Check
that it took effect (in Terminal 2):

```powershell
(Invoke-RestMethod http://127.0.0.1:8080/props).total_slots
```

It should print `1`. Out of curiosity, you can restart llama-server without
`-np 1` and run the same line to see how many slots your build opens by
default. Write that number down, because it is the evidence for cause 2 above.

## 1. v2c control run (about 1 hour)

**What this does:** checks that baking weekend 2's flags into a config gives
the same result as typing them. v2c also turns on two things that shouldn't
change TTFO: the buffered speaker and the prompt cache. With one-turn
conversations the cache can only reuse the system prompt.

```powershell
rtlab bench --config v2c --runs 5 --out results\latest\laptop-v2c
rtlab gate --baseline results\scratch\stt-tiny\summary.json --candidate results\latest\laptop-v2c\summary.json
```

The first line it prints lists the settings that came from the profile.
Expect a **PASS** with TTFO close to 760 / 1047 ms. If it fails, compare
`stages_ms` in both summaries to find which stage moved.

New in the output: **Pauses inside replies.** Write down the "gap after first
phrase" p50 and p95. This is the pause you heard live, now as a number.

## 2. Fix the cache misses (about 1 hour 15 minutes)

**What this does:** shows that the p95 cache misses came from history
trimming and from multiple slots, and that block trimming plus `-np 1` fix them.

First, sliding trimming (weekend 2's behaviour) but with one slot. This run
separates the two causes:

```powershell
rtlab bench --config v2c --runs 3 --conversation --history-trim sliding --out results\scratch\conv-sliding-np1
rtlab cachereport results\scratch\conv-sliding-np1
```

Expected: turns 8 to 19 still say MISS in every run, because the start of the
prompt changes every turn. But `cached` should now show about 20 tokens (the
system prompt) instead of 0. Runs 2 and 3 should no longer get lucky hits from
the previous run. If both are true, both causes are confirmed.

Then the fix, block trimming (the v2c default):

```powershell
rtlab bench --config v2c --runs 5 --conversation --out results\latest\laptop-v2c-conv
rtlab cachereport results\latest\laptop-v2c-conv
rtlab gate --baseline results\scratch\conv-cache\summary.json --candidate results\latest\laptop-v2c-conv\summary.json
```

Expected: after turn 8, a MISS only about every 4th turn (turns 8, 12, 16),
and the turns in between reuse almost the whole prompt. The remaining
misses are also cheaper than before, because right after a trim the prompt
is about half as long. `llm_ttft` p95 should
drop well below weekend 2's 782 ms. The misses that remain are the price of
keeping the prompt short. Write down the "% of prompt tokens reused" line for
both runs.

Why not just keep all the history? The prompt would grow forever, and with
`-c 4096` it would eventually not fit. Block trimming is the simple middle ground.
Milestone 5 (GPU) revisits this.

## 3. v2d: cap the second phrase too (about 1 hour)

**What this does:** tries to remove the pause after the first phrase. A
6-word first phrase plays for about 2 seconds. If the second phrase is a long
sentence, the LLM has to write all of it, and then Kokoro has to synthesize all
of it, before any of it can play. v2d ends the second phrase at a comma or
after 12 words, whichever comes first.

```powershell
rtlab bench --config v2d --runs 5 --out results\latest\laptop-v2d
rtlab gate --baseline results\latest\laptop-v2c\summary.json --candidate results\latest\laptop-v2d\summary.json
```

Expected: TTFO about the same (the first phrase didn't change), so PASS.
Compare "gap after first phrase" and "replies with a gap >= 150 ms" with
step 1. Then listen for yourself, because the numbers come from a simulated
speaker:

```powershell
rtlab talk --config v2c
rtlab talk --config v2d
```

Ask both the same three or four questions. Is the pause gone? Does the extra
cut sound choppy? Write down what you hear. If v2d doesn't clearly help, keep
v2c as the base for the next steps and note why.

## 4. Set up the judge and get a first quality score (30 minutes)

**What this does:** gets a quality number for today's pipeline, before any
quality-risky change. Every later step is compared against this one.

The judge is a stronger model reached through an OpenAI-compatible API. If you
still have your OpenRouter key from llm-cost-optimizer, use that. Using the
same judge model as there keeps what you learned about it valid:

```powershell
$env:JUDGE_API_KEY = "your-openrouter-key"
$env:JUDGE_MODEL = "openai/gpt-6-sol"
```

(`$env:` lasts for this terminal only. To keep it, use `setx JUDGE_API_KEY "..."`
and open a new terminal.) 40 prompts cost a few cents with most judge models.
Check your provider's price page if you want the exact number.

```powershell
New-Item -ItemType Directory -Force results\quality | Out-Null
rtlab answers --config v2c --llm-label lmstudio-Q4_K_M --out results\quality\v2c-lmstudio-q4_k_m.jsonl
rtlab judge results\quality\v2c-lmstudio-q4_k_m.jsonl --limit 5
```

`--limit 5` is a cheap first try. Open the `.judged-...jsonl` file and read
the judge's reasoning for those 5 prompts. Does it make sense? If it does, judge all 40.
Scores already saved are reused, so the first 5 aren't paid for twice:

```powershell
rtlab judge results\quality\v2c-lmstudio-q4_k_m.jsonl
```

It prints the mean score with a 95% confidence interval and the five
lowest-scored prompts. **Read those five replies yourself.** An LLM judge is
not a human: in llm-cost-optimizer two judges disagreed on 37% of labels.
The prompt set has two halves. j01 to j20 are the same everyday turns as the
audio clips. j21 to j40 have answers that can be checked (arithmetic, facts,
times), with a reference answer the judge can use.

## 5. Quantization: Q4_K_M vs Q5_K_M vs Q8_0 vs F16 (about 1.5 hours)

**What this does:** answers "how much quality do we give up for speed?" A GGUF
file stores the model's weights with fewer bits: about 4.5 bits per weight for
Q4_K_M, 5.5 for Q5_K_M, 8.5 for Q8_0, and 16 for F16 (no quantization). Fewer bits
means a smaller file. On your laptop's integrated GPU, generation speed is mostly
limited by how fast the weights can be read from memory, so smaller usually
means faster. The question is what it costs in answer quality.

Use **one repository for all four**, so the only difference is the bit width.
The current Q4_K_M came from lmstudio-community, which doesn't publish every
size. unsloth's repo for this model is expected to have all four (about 18 GB
of downloads in total):

| Quant | Tag | Approx. size |
|-------|-----|--------------|
| Q4_K_M | `unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M` | 2.5 GB |
| Q5_K_M | `unsloth/Qwen3-4B-Instruct-2507-GGUF:Q5_K_M` | 2.9 GB |
| Q8_0 | `unsloth/Qwen3-4B-Instruct-2507-GGUF:Q8_0` | 4.3 GB |
| F16 | `unsloth/Qwen3-4B-Instruct-2507-GGUF:F16` | 8 GB |

I couldn't open Hugging Face from my side to confirm the file list. If
llama-server says a tag doesn't exist, use another repo that has all four,
and use it for all of them.

For each quant, do the following. Q5_K_M is shown here.

1. In Terminal 1, stop llama-server (Ctrl+C) and start it with the next quant:
   ```powershell
   llama-server -hf unsloth/Qwen3-4B-Instruct-2507-GGUF:Q5_K_M -ngl 99 -c 4096 -np 1 --port 8080
   ```
   While it loads, find the lines that mention `model buffer size` (for
   example `Vulkan0 model buffer size = ... MiB`) and write the number down.
   That is the memory the weights take.
2. In Terminal 2, collect answers and judge them:
   ```powershell
   rtlab answers --config v2c --llm-label Q5_K_M --out results\quality\v2c-q5_k_m.jsonl
   rtlab judge results\quality\v2c-q5_k_m.jsonl
   ```

`rtlab answers` prints **generation tok/s** and **prompt processing tok/s**.
These are the two LLM speed numbers that change with the quant. STT and TTS
don't change, so there's no need to run the full 1-hour bench four times.

When all four are done, compare each quant directly with F16, the
full-quality reference. Pairwise is fairer than comparing two averages, because the
judge sees both replies side by side, in both orders:

```powershell
rtlab judge --pairwise results\quality\v2c-f16.jsonl results\quality\v2c-q4_k_m.jsonl
rtlab judge --pairwise results\quality\v2c-f16.jsonl results\quality\v2c-q5_k_m.jsonl
rtlab judge --pairwise results\quality\v2c-f16.jsonl results\quality\v2c-q8_0.jsonl
```

How to read it: "A better / tie / B better" counts prompts. The sign test
asks whether a split that uneven could come from chance. "No clear
difference" means the smaller quant held up on this prompt set. It doesn't
prove the two are identical; 40 prompts can only catch fairly large
differences. The "same winner in both orders" percentage shows how much the
judge's verdicts depend on which reply it sees first.

Then choose: the fastest quant with no clear quality loss. If that isn't the
Q4_K_M you've been using, run the full pipeline once with it (about 1 hour),
so the staircase has a real TTFO number for it:

```powershell
rtlab bench --config v2d --runs 5 --llm-label unsloth-Q5_K_M --out results\scratch\quant-q5_k_m
rtlab gate --baseline results\latest\laptop-v2d\summary.json --candidate results\scratch\quant-q5_k_m\summary.json
```

Use v2c instead of v2d if step 3 kept v2c.

## 6. v3: shorter spoken answers (about 1.5 hours)

**What this does:** tests a system prompt written for speech. Shorter replies
mean less audio to synthesize, the user can talk again sooner, and there are fewer
chances for a pause. The risk is answers that are too terse to be useful.
The judge checks that risk.

Keep llama-server on the quant you chose in step 5. First, quality:

```powershell
rtlab answers --config v2c --llm-label CHOSEN --out results\quality\v2c-chosen.jsonl
rtlab answers --config v3 --llm-label CHOSEN --out results\quality\v3-chosen.jsonl
rtlab judge results\quality\v3-chosen.jsonl
rtlab judge --pairwise results\quality\v2c-chosen.jsonl results\quality\v3-chosen.jsonl
```

(If CHOSEN is a quant you already collected v2c answers for in step 5, reuse
that file instead of running the first line again.)

Look at "spoken words per reply" for both runs, and at the pairwise verdict.
Also open `v3-chosen.jsonl` and read j37: it asks for detail, and the short prompt
says "unless the user asks for more detail". Did the model give more detail?

Then speed, if the pairwise result shows no clear loss:

```powershell
rtlab bench --config v3 --runs 5 --llm-label CHOSEN --out results\latest\laptop-v3
rtlab gate --baseline results\latest\laptop-v2d\summary.json --candidate results\latest\laptop-v3\summary.json
```

TTFO may barely move, because the first phrase was already capped. The real
win shows up elsewhere: replies are shorter, and pauses are fewer. Compare the gap
numbers with step 3, and listen with `rtlab talk --config v3`. If the judge
says v3 is clearly worse, try a softer wording in `SPOKEN_SHORT_PROMPT`
(`src/rtlab/engine/__init__.py`), for example "two to four sentences", and run
this step again. Write down which wording you tested.

## 7. Barge-in: onset-to-silence reaction time (about 45 minutes)

**What this does:** measures how fast the assistant goes quiet when you talk
over it. This is the other half of feeling responsive. Until now, the
"interrupt reaction" number only covered the engine's part. It started when VAD
had *already* decided you were speaking. This step adds the VAD's part.

Record six short interruptions, the same way you recorded the test set.
Leave about a second of quiet before you speak:

```powershell
rtlab record --prompts testset\bargein_prompts_v1.txt --out testset\bargein --version v1
```

Then run:

```powershell
rtlab bargein --config v3 --runs 5 --out results\latest\laptop-v3-bargein
```

For each test clip, it starts the reply and waits a random 0.8 to 2.5 s after
the reply becomes audible. Then it feeds an interruption clip into the VAD in
real time, 32 ms at a time, like a microphone. It prints:

| Line | Meaning | What to expect |
|------|---------|----------------|
| onset -> VAD detects | your speech starts until VAD is sure | at least 96 ms, because VAD waits for 3 frames of speech so a cough doesn't stop the reply |
| detect -> silent | VAD decided until output stopped | a few ms: cancel the tasks, clear the buffer |
| onset -> silent | the total: what you experience | about 100 to 200 ms |
| TTFO of the next turn | how fast it answers what you said | compare with normal TTFO; a TTS thread from the cut-off reply may still be finishing |

It also counts the trials where the reply had already ended before the
interruption ("reply already over"). With v3's short answers there may be a few.

What it can't see: the delay of your sound card and Windows audio
buffers after the engine stops sending audio (typically tens of ms). Write that
down as a known gap.

Then try it live with headphones: `rtlab talk --config v3`, and talk over it.
The live traces in `results\live\` now record interruptions that happen
after the text was finished but while audio was still playing. Before, those
weren't traced.

## 8. Charts, baselines, commit (15 minutes)

```powershell
rtlab chart results\latest\laptop-v0 results\latest\laptop-v1 results\latest\laptop-v2 results\latest\laptop-v2a results\latest\laptop-v2b results\latest\laptop-v2c results\latest\laptop-v2d results\latest\laptop-v3 --out docs\img
foreach ($v in "v2c","v2d","v3") {
  New-Item -ItemType Directory -Force results\baselines\laptop-$v | Out-Null
  Copy-Item results\latest\laptop-$v\summary.json results\baselines\laptop-$v\
}
git add results docs testset
git commit -m "Weekend 3: v2c defaults, cache fix, v2d, judge, quantization, v3, barge-in"
git push
```

Leave out any config you decided not to keep. `testset` is in the commit
because of the new barge-in clips and their manifest. The judged files in
`results\quality\` are small and worth committing. They record which judge
gave which score.

## Template: docs/NOTES_weekend3.md

```markdown
# Weekend 3 notes

Machine: laptop, power mode: ____, date: ____
llama-server default slots without -np 1: ____

## Speed

| Step | Folder | TTFO p50 | TTFO p95 | llm_ttft p95 | gap after 1st phrase p50 / p95 | % replies with gap >= 150 ms | Gate |
|------|--------|----------|----------|--------------|-------------------------------|------------------------------|------|
| 1 v2c | latest/laptop-v2c | | | | | | |
| 2 conv sliding, np 1 | scratch/conv-sliding-np1 | | | | | | n/a |
| 2 conv block, np 1 | latest/laptop-v2c-conv | | | | | | |
| 3 v2d | latest/laptop-v2d | | | | | | |
| 6 v3 | latest/laptop-v3 | | | | | | |

Prompt cache reused: sliding ____ %, block ____ %

## Quantization

| Quant | Weights memory (MiB) | Gen tok/s | Prompt tok/s | Judge mean (95% CI) | vs F16: A / tie / B, p |
|-------|----------------------|-----------|--------------|---------------------|------------------------|
| Q4_K_M | | | | | |
| Q5_K_M | | | | | |
| Q8_0 | | | | | |
| F16 | | | | | (reference) |

Chosen: ____ because ____

## Short answers

| Config | Words per reply (mean) | Judge mean | Pairwise v2c vs v3 |
|--------|------------------------|------------|--------------------|
| v2c | | | |
| v3 | | | |

Did j37 ("explain in detail") get a longer answer? ____

## Barge-in

| onset -> detect p50/p95 | detect -> silent p50/p95 | onset -> silent p50/p95 | next-turn TTFO p50 | reply already over |
|-------------------------|--------------------------|-------------------------|--------------------|--------------------|
| | | | | |

## What I heard (live)

v2c vs v2d pause: ____
v3 answers: ____
Interrupting: ____
```
