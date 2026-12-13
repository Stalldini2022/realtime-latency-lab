"""Stage settings that go with each staircase config.

Weekend 2 found settings outside the engine that clearly helped on the laptop:

- ``--tts-threads 4 --stt-threads 4``: split the 8 cores instead of letting
  Kokoro (PyTorch) and faster-whisper each try to use all of them;
- ``OMP_WAIT_POLICY=PASSIVE``: idle OpenMP threads sleep instead of spinning,
  so they stop stealing CPU from the next stage;
- ``--stt-model tiny.en``: 164 ms STT instead of ~600 ms, WER 1.8% on test set v1;
- ``--cache-prompt``: llama-server reuses the already-processed start of the prompt.

From v2c on these are the defaults, so ``rtlab bench --config v2c`` needs no
extra flags. Older configs keep their old defaults so their baselines still
reproduce. Any flag you pass on the command line still wins.
"""

from __future__ import annotations

import os

BASE = {
    "stt_model": "base.en",
    "stt_threads": 0,
    "tts_threads": 0,
    "cache_prompt": False,
    "omp_wait_policy": None,
    "sink": "paced",  # RecordingSink(pace): TTS waits while each chunk "plays"
    "history_trim": None,  # None = whatever the engine config says
}

WEEKEND2_WINNERS = {
    "stt_model": "tiny.en",
    "stt_threads": 4,
    "tts_threads": 4,
    "cache_prompt": True,
    "omp_wait_policy": "PASSIVE",
    "sink": "buffered",  # BufferedSink: behaves like the live speaker
}

PROFILES = {
    "v2c": WEEKEND2_WINNERS,
    "v2d": WEEKEND2_WINNERS,
    "v3": WEEKEND2_WINNERS,
}


def defaults_for(config: str) -> dict:
    return {**BASE, **PROFILES.get(config, {})}


def apply(args) -> dict:
    """Fill every stage argument left as None from the config's profile.
    Returns the settings that came from the profile (recorded in summary.json)."""
    from_profile = {}
    for key, value in defaults_for(args.config).items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)
            if value is not None:
                from_profile[key] = value
    return from_profile


def set_env(args) -> None:
    """Must run before PyTorch / CTranslate2 are imported: OpenMP reads its
    settings once, when the library loads. An OMP_WAIT_POLICY you set yourself wins."""
    if args.omp_wait_policy not in (None, "unset") and not os.environ.get("OMP_WAIT_POLICY"):
        os.environ["OMP_WAIT_POLICY"] = args.omp_wait_policy
