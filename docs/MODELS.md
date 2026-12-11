# Models, libraries and licenses

Licenses change. Each entry says where the license was read and when. Before
pinning a model version, re-read its model card or LICENSE file and update the
date here. The README's license table is generated from this file.

Rule for this project: only permissive licenses (MIT, Apache-2.0, BSD) for
anything that ships in or is required by the pipeline. Nothing that requires
displaying a company's brand or putting a company's name in our project.

## Pipeline models

| Stage | Choice | License | Checked | Why this one |
|-------|--------|---------|---------|--------------|
| VAD / end of turn | **Silero VAD** | MIT | 2026-12-11, [GitHub repo](https://github.com/snakers4/silero-vad) sidebar and README ("Published under permissive license (MIT)") | Small, fast on CPU, ships an ONNX model, streaming-friendly. Note: one README badge's alt text says "CC BY-NC 4.0" while the badge and LICENSE link say MIT; re-check the LICENSE file when pinning. |
| STT engine | **faster-whisper** | MIT | 2026-12-11, [GitHub repo](https://github.com/SYSTRAN/faster-whisper) | CTranslate2 backend with CPU int8 (laptop) and CUDA (pod). |
| STT weights | **distil-large-v3** (GPU), **small.en / base.en** (laptop) | MIT | 2026-12-11, [distil-large-v3 card](https://huggingface.co/distil-whisper/distil-large-v3) ("inherits the MIT license from ... Whisper") | Distilled model is much smaller than large-v3 for English. English-only, which matches the test set. |
| LLM | **Qwen3-4B-Instruct-2507** (GGUF for llama.cpp, safetensors for vLLM/SGLang) | Apache-2.0 | 2026-12-11, [model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | Fits the 1B-8B range, a non-thinking instruct variant (no long reasoning preamble before the first useful token), quantized GGUFs widely available. Smaller (Qwen3-1.7B) and larger (Qwen3-8B) siblings give a size axis; check each card's license before use. |
| TTS | **Kokoro-82M** | Apache-2.0 (weights and `kokoro` code) | 2026-12-11, [model card](https://huggingface.co/hexgrad/Kokoro-82M), [code](https://github.com/hexgrad/kokoro) | 82M parameters, so fast enough for CPU streaming; generates per phrase, which fits first-clause TTS. |
| TTS text front end | **misaki** (G2P) | Apache-2.0 | 2026-12-11, [repo](https://github.com/hexgrad/misaki) | Kokoro's default phonemizer. |
| Talking head (optional, M7) | not chosen yet | to verify | | Several open lip-sync models have non-commercial weights or depend on non-commercial face detectors. Decide in M7 with a fresh check. |

### What we deliberately avoid

- **espeak-ng** (optional out-of-vocabulary fallback for Kokoro/misaki) is
  **GPL-3.0-or-later** (checked 2026-12-11, [Debian copyright file](https://metadata.ftp-master.debian.org/changelogs/main/e/espeak-ng/stable_copyright)).
  We run misaki with `fallback=None` by default so the default pipeline is
  permissive-only. Note: installing `kokoro` also installs `espeakng-loader`,
  which bundles the espeak-ng library; it is present on disk but not called
  unless `--espeak-fallback` is passed. This repo does not redistribute it. If quality on rare words needs it, it becomes an opt-in
  extra, documented as GPL.
- **Llama 3.x** models: the community license requires prominently displaying
  "Built with Llama" and naming derived models starting with "Llama"
  (checked 2026-12-11, [license](https://dev.meta.ai/llama/llama3_2/license)).
  That conflicts with the project rule of no company branding.
- **Gemma** models: custom terms of use rather than a standard open license.

## Serving and tooling

| Component | License | Checked |
|-----------|---------|---------|
| llama.cpp | MIT | 2026-12-11, [inference engine comparison](https://jeffcarp.github.io/ml-hyperpolyglot/inference.html); confirm in repo LICENSE when pinning |
| vLLM | Apache-2.0 | same source |
| SGLang | Apache-2.0 | same source |
| jiwer (WER) | Apache-2.0 | 2026-12-11, [repo](https://github.com/jitsi/jiwer) |
