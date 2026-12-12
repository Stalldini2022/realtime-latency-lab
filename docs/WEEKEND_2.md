# Weekend 2: find and shrink the biggest stage (laptop only)

## What weekend 1 showed

From `results/latest/laptop-v{0,1,2}/summary.json` (5 runs x 20 clips each):

| Config | TTFO p50 | TTFO p95 | STT p50 | LLM first token p50 | TTS first audio p50 |
|--------|----------|----------|---------|---------------------|---------------------|
| v0 | 11.1 s | 17.8 s | 354 ms | 66 ms | 10.6 s |
| v1 | 2.8 s | 9.0 s | 682 ms | 104 ms | 2.1 s |
| v2 | 2.3 s | 4.4 s | 602 ms | 107 ms | 1.4 s |

The stage times come from the `stages_ms` block of each summary. Charts:
`docs/img/staircase.png`, `docs/img/stages.png`.

What the numbers say:

1. **"TTS first audio" is the biggest block.** In weekend 1 it measured two
   things together: waiting for the LLM to finish the first phrase, *and*
   Kokoro synthesizing it. The tracer now has a `first phrase ready` mark, so
   this weekend splits them.
2. **STT is the second biggest**, around 0.6 s at p50 for `base.en` on CPU.
   Oddly, it was 354 ms in v0 but around 600 ms in v1/v2. One possible
   explanation is CPU contention: TTS threads still busy (or spinning) when the next
   clip's STT starts. That is a hypothesis; step 4 tests it.
3. **LLM first token is small in the bench** (about 100 ms) because each clip
   is a fresh conversation. **In live mode it grew from 129 ms to 692 ms over
   9 turns** (`results/live/live-v2-*.jsonl`) as the history got longer and
   the whole prompt was re-processed each turn. That's what prompt caching (v4)
   fixes. Step 6 measures it.
4. Replies contained markdown and emoji (`**bold**`, lists, emoji). They are
   sent to TTS as-is. Step 2 removes them without changing any words.

## Rules for this weekend

- One change per step. 5 runs per step. Compare with the step before using
  `rtlab gate`, and keep the result only if it passes in the right direction.
- Same setup every session: charger in, same power mode, heavy apps closed,
  `llama-server` started with the same command as weekend 1.
- Write what you see in `docs/NOTES_weekend2.md` (template at the bottom)
  as you go. The README only gets numbers you actually measured.
- No GPU this weekend (see the end).

## 0. Update (5 minutes)

```powershell
cd $HOME\realtime-latency-lab
git pull
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,local,charts]"
pytest
```

Terminal 1, same as weekend 1:

```powershell
llama-server -hf lmstudio-community/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M -ngl 99 -c 4096 --port 8080
```

## 1. Re-run v2 with the new first-phrase mark (control run)

```powershell
rtlab bench --config v2 --runs 5 --out results\latest\laptop-v2
rtlab gate --baseline results\baselines\laptop-v2\summary.json --candidate results\latest\laptop-v2\summary.json
```

Nothing changed in the pipeline, so the gate should **PASS**. If it fails,
your laptop's day-to-day noise is bigger than the gate's band. Write that down
before going further, because every later comparison depends on it.

The stage table now shows `first_phrase` (waiting for the LLM to produce the
first phrase) separately from `tts_ttfa` (Kokoro synthesis only).

## 2. v2a: speakable text

Removes markdown symbols and emoji before TTS. The words stay the same.

```powershell
rtlab bench --config v2a --runs 5 --out results\latest\laptop-v2a
rtlab gate --baseline results\latest\laptop-v2\summary.json --candidate results\latest\laptop-v2a\summary.json
```

Also listen to a few replies in live mode (`rtlab talk --config v2a`). Is
anything read out oddly?

## 3. v2b: cap the first phrase at 6 words

Kokoro synthesizes a phrase all at once, so a shorter first phrase should
produce audio sooner. If the reply has no comma or period within 6 words, the
first phrase is cut at the 6th word.

```powershell
rtlab bench --config v2b --runs 5 --out results\latest\laptop-v2b
rtlab gate --baseline results\latest\laptop-v2a\summary.json --candidate results\latest\laptop-v2b\summary.json
```

Cost to check by ear: a mid-clause cut can sound slightly unnatural. Try
`rtlab talk --config v2b` and judge for yourself. Record your impression.

## 4. CPU thread budget (tests the contention hypothesis)

STT, TTS and llama-server all share the same CPU and memory. First find your
core count:

```powershell
Get-CimInstance Win32_Processor | Select-Object NumberOfCores, NumberOfLogicalProcessors
```

Then try splitting the cores instead of letting each library grab all of
them. Use whichever of v2a/v2b won, shown here as v2b. Replace `N` with about
half your physical cores:

```powershell
rtlab bench --config v2b --runs 5 --tts-threads N --stt-threads N --out results\scratch\threads-split
$env:OMP_WAIT_POLICY = "PASSIVE"
rtlab bench --config v2b --runs 5 --out results\scratch\omp-passive
Remove-Item Env:OMP_WAIT_POLICY
```

`OMP_WAIT_POLICY=PASSIVE` asks OpenMP threads to sleep instead of spinning
when idle. Whether the Windows PyTorch build honors it is part of what you're
testing. Both settings are recorded in `summary.json`.

Compare STT p50 and TTFO against step 3's result with `rtlab gate`. If either
setting helps clearly, it becomes the default for later runs (and the
explanation for weekend 1's STT jump). If neither helps, the hypothesis is
wrong, and that is worth writing down too.

## 5. STT model size: speed vs. accuracy

```powershell
rtlab bench --config v2b --runs 5 --stt-model tiny.en --out results\scratch\stt-tiny
rtlab bench --config v2b --runs 5 --stt-model small.en --out results\scratch\stt-small
```

For each run, note STT p50/p95 and **STT word error rate** (printed at the
end). Weekend 1's `base.en` WER was 0.036 on test set v1. A faster model that
mishears more often makes the whole conversation worse, so the choice is a
tradeoff to state openly, not just the fastest option. Add `--tts-threads` /
`--stt-threads` here if step 4 showed they help.

## 6. Prompt caching in a growing conversation (v4 preview)

`--conversation` plays all 20 clips as one conversation, like live mode, so
the history grows each turn. Run it without and then with llama-server's
prompt cache:

```powershell
rtlab bench --config v2b --runs 5 --conversation --out results\scratch\conv-nocache
rtlab bench --config v2b --runs 5 --conversation --cache-prompt --out results\scratch\conv-cache
rtlab gate --baseline results\scratch\conv-nocache\summary.json --candidate results\scratch\conv-cache\summary.json
```

Look at `llm_ttft` in both. Each turn's `meta.llm_server_timings` in the run
files also shows `prompt_n` (prompt tokens processed) and `prompt_ms`. With
caching, `prompt_n` should stay small even late in the conversation. This is
the laptop preview of staircase step v4. The GPU version comes in milestone 5.

## 7. Charts and baselines

```powershell
rtlab chart results\latest\laptop-v0 results\latest\laptop-v1 results\latest\laptop-v2 results\latest\laptop-v2a results\latest\laptop-v2b --out docs\img
```

For each config whose result you're keeping, make it the baseline:

```powershell
foreach ($v in "v2","v2a","v2b") {
  New-Item -ItemType Directory -Force results\baselines\laptop-$v | Out-Null
  Copy-Item results\latest\laptop-$v\summary.json results\baselines\laptop-$v\
}
git add results docs
git commit -m "Weekend 2: first-phrase split, v2a, v2b, thread and STT experiments"
git push
```

`results\scratch\` is for experiments. Copy a scratch result into
`results\latest\` only once it becomes part of the staircase.

## Why no GPU this weekend

Every bottleneck found so far (TTS synthesis on CPU, STT on CPU, CPU
contention, prompt re-processing) can be measured and improved on the laptop
for free. Renting now would mostly hide these problems behind faster hardware
before you understand them, and that understanding is what the write-up is
about. The first GPU weekend (milestone 5) moves STT, LLM and TTS to CUDA and
is the right time to compare.

## Template: docs/NOTES_weekend2.md

```markdown
# Weekend 2 notes

Machine: laptop, power mode: ____, date: ____

| Step | Command (folder) | TTFO p50 | TTFO p95 | STT p50 | first_phrase p50 | tts_ttfa p50 | WER | Gate vs previous |
|------|------------------|----------|----------|---------|------------------|--------------|-----|------------------|
| 1 control v2 | laptop-v2 | | | | | | | |
| 2 v2a | laptop-v2a | | | | | | | |
| 3 v2b | laptop-v2b | | | | | | | |
| 4 threads | scratch/threads-split | | | | | | | |
| 4 omp passive | scratch/omp-passive | | | | | | | |
| 5 tiny.en | scratch/stt-tiny | | | | | | | |
| 5 small.en | scratch/stt-small | | | | | | | |
| 6 conv, no cache | scratch/conv-nocache | | | | | | | |
| 6 conv, cache | scratch/conv-cache | | | | | | | |

For each step, one paragraph: what changed, why the numbers moved (or didn't),
and what it cost (quality, naturalness, memory).
```
