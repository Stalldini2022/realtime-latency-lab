# Weekend run: real models on one laptop

Goal for this weekend: record the test set, run the real pipeline end to end,
and get the first honest numbers for **v0** (sequential), then **v1** and
**v2** (streaming, first clause). Everything runs on the laptop. No GPU rental
is needed this weekend (see the last section).

Everything here is PowerShell on Windows. Use a **wired headset or
headphones** for live mode: with laptop speakers, the assistant hears itself
and interrupts itself.

## 0. Before every benchmark session (keeps runs comparable)

- Plug in the charger and set **Settings > System > Power > Power mode** to the
  same mode every time (for example "Best performance").
- Close heavy apps (browser tabs with video, games, other model servers).
- Write the power mode and anything unusual into your notes; results record
  the platform but not these settings.

## 1. Install tools (once, about 15 minutes plus downloads)

```powershell
winget install -e --id Python.Python.3.12
winget install -e --id Git.Git
winget install --id ggml.llamacpp --exact --source winget
```

Open a **new** PowerShell window so the new commands are on PATH, then check:

```powershell
py -3.12 --version
llama-server --version
llama-server --list-devices
```

`--list-devices` should show a Vulkan device for the Radeon GPU. If it shows
only CPU, the LLM will still run, just slower; note it in your results.

Python 3.12, not 3.13: some speech dependencies don't ship 3.13 wheels yet.

## 2. Get the code and install it

```powershell
cd $HOME
git clone https://github.com/Stalldini2022/realtime-latency-lab.git
cd realtime-latency-lab
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,local]"
python -m spacy download en_core_web_sm
pytest
```

`pytest` should report all tests passing. `.[local]` installs faster-whisper,
Kokoro, Silero VAD, sounddevice and friends (PyTorch CPU comes with Kokoro).

## 3. Start the LLM server (terminal 1, leave it running)

```powershell
llama-server -hf lmstudio-community/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M -ngl 99 -c 4096 --port 8080
```

- `-hf` downloads the model file (about 2.5 GB) the first time and caches it.
- `-ngl 99` puts all layers on the GPU (Vulkan). `-c 4096` is the context size;
  our turns are short, and a smaller context uses less memory.
- It's ready when it prints that the server is listening on port 8080.

Quick check from another terminal:

```powershell
Invoke-RestMethod http://127.0.0.1:8080/v1/models
```

## 4. Record the test set (terminal 2, about 15 minutes)

```powershell
cd $HOME\realtime-latency-lab
.\.venv\Scripts\Activate.ps1
rtlab record --prompts testset\prompts_v1.txt --out testset --version v1
```

For each of the 20 lines: press Enter, read the line naturally, wait about one
second, press Enter. To redo one clip: `rtlab record --only c07`.
This writes `testset\clips\*.wav` and `testset\manifest.json` (checksums and
reference transcripts). After this, don't edit the clips: any change makes
the checksum check fail, by design.

Privacy: the clips are your voice. If the repo is public and you'd rather not
publish them, commit only `manifest.json` and keep the WAVs local.

## 5. Smoke test (a couple of minutes)

```powershell
rtlab bench --config v0 --runs 1 --warmup 1 --pace 0 --out results\scratch\smoke
```

First use downloads the Whisper `base.en` model and the Kokoro weights. Check
that the printed transcripts make sense in
`results\scratch\smoke\run_00.jsonl` (`meta.transcript` and `meta.reply`).
Smoke-test numbers are not results: one run, no pacing.

## 6. Real runs: v0, v1, v2 (5 runs each)

```powershell
rtlab bench --config v0 --runs 5 --out results\latest\laptop-v0
rtlab bench --config v1 --runs 5 --out results\latest\laptop-v1
rtlab bench --config v2 --runs 5 --out results\latest\laptop-v2
```

Each prints p50/p95/p99 per stage, TTFO spread across runs, STT word error
rate, TTS real-time factor, and the waterfall. Each run plays back in real
time (`--pace 1`), so a run takes at least as long as all the spoken replies.

Then make these the baselines the CI gate compares future runs against:

```powershell
foreach ($v in "v0","v1","v2") {
  New-Item -ItemType Directory -Force results\baselines\laptop-$v | Out-Null
  Copy-Item results\latest\laptop-$v\summary.json results\baselines\laptop-$v\
}
```

Check run-to-run noise by repeating one config later and gating it:

```powershell
rtlab bench --config v2 --runs 5 --out results\latest\laptop-v2
rtlab gate --baseline results\baselines\laptop-v2\summary.json --candidate results\latest\laptop-v2\summary.json
```

An unchanged config should PASS. If it fails, the noise band is too tight for
this laptop. That's a finding to write down, not a bug to hide.

## 7. Talk to it (the fun part)

```powershell
rtlab devices
rtlab talk --config v2
```

`rtlab devices` lists every audio device and shows which speaker and mic
`talk` will try first (it prefers Windows WASAPI and opens each device at its
own sample rate and channel count, resampling in software). If it picks the
laptop speakers instead of your headset, choose devices by index or part of
the name:

```powershell
rtlab talk --config v2 --output-device "Headset Earphone" --input-device "Headset Microphone"
```

`talk` prints which devices it opened before loading the models, so a device
problem shows up in seconds. `rtlab record` takes `--input-device` too.

Speak, pause, and it answers. Talk over it to interrupt. Each turn prints its
waterfall. Ctrl+C quits and saves the traces to `results\live\`. Live numbers
are for feel and debugging; published numbers come from `rtlab bench`.

## 8. Wrap up

```powershell
git add testset\manifest.json testset\prompts_v1.txt results\baselines results\latest
git commit -m "Laptop v0-v2 baselines on test set v1"
git push
```

## What these numbers mean (and don't)

- **All stages on one machine.** The LLM (integrated GPU) and STT/TTS (CPU)
  share the same memory, so they slow each other down. That's real for this
  setup, and it's why results are labelled `laptop`.
- **TTFO starts at end of turn.** The silence wait to decide you've stopped
  talking (`--hangover-ms`, default 400) comes *before* that. Each summary
  reports it separately so it isn't hidden.
- **Prompt caching is off** (`cache_prompt: false`) until step v4, so every
  turn pays the full prompt cost.
- **Interrupting STT/TTS:** they run in worker threads that can't be stopped
  mid-call. Playback goes silent immediately, but the current computation
  finishes in the background. Recorded as a known limit.

## Should you rent a GPU this weekend?

Not yet. Everything this weekend (v0-v2) is about the pipeline's structure,
and the laptop is the right place to debug it at no cost. Rented time pays off
starting in milestone 5, when the work needs CUDA (vLLM, SGLang, faster
Whisper on GPU, prefix caching under load). Renting before the pipeline is
debugged mostly pays for setup time.

If you want an early comparison point anyway, keep it to one short RTX 4090
session that reruns exactly step 6 with `--machine-label rtx4090`. Log it in
`docs/spend_log.md`, and **stop the pod as soon as the run finishes**.
