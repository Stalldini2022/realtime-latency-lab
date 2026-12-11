"""Versioned test set: manifest building, verification, recording, WER.

manifest.json:
    {"version": "v1", "sample_rate": 16000,
     "clips": [{"id": "c01", "file": "clips/c01.wav", "sha256": "...",
                "duration_s": 2.31, "text": "reference transcript"}]}

Any change to a clip changes its SHA-256, and ``load`` refuses a mismatch, so
results can't silently come from a different test set.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Clip:
    id: str
    path: Path
    text: str
    duration_s: float
    sha256: str


@dataclass
class TestSet:
    version: str
    clips: list[Clip]
    manifest_sha256: str


def load(manifest_path: str | Path, verify: bool = True) -> TestSet:
    from .audio.io import sha256_file

    mp = Path(manifest_path)
    raw = mp.read_bytes()
    m = json.loads(raw)
    clips = []
    for c in m["clips"]:
        path = (mp.parent / c["file"]).resolve()
        if verify:
            got = sha256_file(path)
            if got != c["sha256"]:
                raise ValueError(f"{path}: checksum mismatch (manifest {c['sha256'][:12]}, file {got[:12]}). Bump the test set version if this change is intended.")
        clips.append(Clip(c["id"], path, c["text"], c["duration_s"], c["sha256"]))
    return TestSet(m["version"], clips, hashlib.sha256(raw).hexdigest())


def build_manifest(folder: str | Path, version: str, texts: dict[str, str]) -> Path:
    """Write manifest.json for every clips/*.wav that has a reference text."""
    import soundfile as sf

    from .audio.io import sha256_file

    folder = Path(folder)
    clips = []
    for wav in sorted((folder / "clips").glob("*.wav")):
        cid = wav.stem
        if cid not in texts:
            continue
        info = sf.info(str(wav))
        clips.append({
            "id": cid,
            "file": f"clips/{wav.name}",
            "sha256": sha256_file(wav),
            "duration_s": round(info.frames / info.samplerate, 3),
            "text": texts[cid],
        })
    out = folder / "manifest.json"
    out.write_text(json.dumps({"version": version, "sample_rate": 16000, "clips": clips}, indent=2), encoding="utf-8")
    return out


def read_prompts(path: str | Path) -> list[tuple[str, str]]:
    """Lines of 'id<TAB or |>text'; blank lines and # comments ignored."""
    items = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        cid, text = re.split(r"\s*\|\s*|\t", line, maxsplit=1)
        items.append((cid.strip(), text.strip()))
    return items


def record_interactive(prompts_path: str | Path, out_folder: str | Path, version: str, only: list[str] | None = None) -> Path:
    """Record each prompt from the default microphone at 16 kHz mono.
    Press Enter to start, read the line, wait about one second, press Enter to stop."""
    import sounddevice as sd

    from .audio.io import write_wav

    out_folder = Path(out_folder)
    prompts = read_prompts(prompts_path)
    for cid, text in prompts:
        if only and cid not in only:
            continue
        input(f"\n[{cid}] Press Enter, then say:\n    {text}\n")
        frames: list[np.ndarray] = []
        stream = sd.InputStream(samplerate=16000, channels=1, dtype="float32", callback=lambda d, *_: frames.append(d.copy()))
        with stream:
            input("    recording... wait ~1 s after you finish, then press Enter")
        audio = np.concatenate(frames)[:, 0] if frames else np.zeros(0, dtype=np.float32)
        write_wav(out_folder / "clips" / f"{cid}.wav", audio)
        print(f"    saved {len(audio) / 16000:.1f} s")
    return build_manifest(out_folder, version, dict(prompts))


_PUNCT = re.compile(r"[^\w\s']")


def normalize(text: str) -> str:
    return " ".join(_PUNCT.sub(" ", text.lower()).split())


def wer(references: list[str], hypotheses: list[str]) -> float:
    import jiwer

    return float(jiwer.wer([normalize(r) for r in references], [normalize(h) for h in hypotheses]))
