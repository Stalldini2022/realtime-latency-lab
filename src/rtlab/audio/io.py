"""Audio file and device helpers. Device access (sounddevice) is imported lazily."""

from __future__ import annotations

import asyncio
import hashlib
import queue
import threading
from pathlib import Path

import numpy as np

from ..stages.base import AudioChunk


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def read_wav_16k_mono(path: str | Path) -> np.ndarray:
    """Read a WAV as float32 mono at 16 kHz. Test clips are recorded at 16 kHz,
    so a different rate is an error rather than a silent resample."""
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != 16000:
        raise ValueError(f"{path}: sample rate {sr}, expected 16000")
    return data.mean(axis=1).astype(np.float32)


def write_wav(path: str | Path, pcm_f32: np.ndarray, sr: int = 16000) -> None:
    import soundfile as sf

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), pcm_f32, sr, subtype="PCM_16")


def f32_to_pcm16(x: np.ndarray) -> bytes:
    return (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def pcm16_to_f32(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype="<i2").astype(np.float32) / 32768.0


class SpeakerSink:
    """Plays AudioChunks on the default output device.

    ``play`` only queues audio (returns immediately); a device callback pulls
    from the queue. ``stop`` clears the queue so playback goes silent within
    one device block (~20 ms). ``playing`` tells the caller whether audible
    output is in progress (used to decide whether speech is a barge-in).
    """

    def __init__(self, sample_rate: int = 24000, block: int = 480):
        import sounddevice as sd

        self.sample_rate = sample_rate
        self._q: "queue.Queue[np.ndarray]" = queue.Queue()
        self._buf = np.zeros(0, dtype=np.float32)
        self._lock = threading.Lock()
        self.first_audible_ns: int | None = None
        self._stream = sd.OutputStream(samplerate=sample_rate, channels=1, dtype="float32", blocksize=block, callback=self._cb)
        self._stream.start()

    def _cb(self, outdata, frames, time_info, status):  # runs on the audio thread
        with self._lock:
            while len(self._buf) < frames and not self._q.empty():
                self._buf = np.concatenate([self._buf, self._q.get_nowait()])
            n = min(frames, len(self._buf))
            outdata[:n, 0] = self._buf[:n]
            outdata[n:, 0] = 0
            self._buf = self._buf[n:]

    @property
    def playing(self) -> bool:
        with self._lock:
            return len(self._buf) > 0 or not self._q.empty()

    async def play(self, chunk: AudioChunk) -> None:
        if chunk.sample_rate != self.sample_rate:
            raise ValueError(f"chunk at {chunk.sample_rate} Hz, sink at {self.sample_rate} Hz")
        self._q.put(pcm16_to_f32(chunk.pcm))
        await asyncio.sleep(0)

    async def stop(self) -> None:
        with self._lock:
            self._buf = np.zeros(0, dtype=np.float32)
            while not self._q.empty():
                self._q.get_nowait()

    def close(self) -> None:
        self._stream.stop()
        self._stream.close()
