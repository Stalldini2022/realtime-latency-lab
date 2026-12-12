"""Audio file and device helpers. Device access (sounddevice) is imported lazily."""

from __future__ import annotations

import asyncio
import hashlib
import queue
import sys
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
    """Plays 24 kHz mono AudioChunks on a real output device.

    The device is opened at its own rate and channel count (see
    ``devices.open_stream``); audio is resampled and copied to every channel.
    ``play`` only queues audio; the device callback pulls from the queue.
    ``stop`` clears the queue so output goes silent within one block (~20 ms).
    ``playing`` says whether audible output is in progress.
    """

    def __init__(self, sample_rate: int = 24000, device=None, sd=None):
        if sd is None:
            import sounddevice as sd

        from .devices import LinearResampler, open_stream

        self.sample_rate = sample_rate
        self._q: "queue.Queue[np.ndarray]" = queue.Queue()
        self._buf = np.zeros(0, dtype=np.float32)
        self._lock = threading.Lock()

        def factory(choice):
            ch = choice.channels

            def cb(outdata, frames, time_info, status):  # audio thread
                with self._lock:
                    while len(self._buf) < frames and not self._q.empty():
                        self._buf = np.concatenate([self._buf, self._q.get_nowait()])
                    n = min(frames, len(self._buf))
                    outdata[:n, :] = np.repeat(self._buf[:n, None], ch, axis=1)
                    outdata[n:, :] = 0
                    self._buf = self._buf[n:]
            return cb

        self._stream, self.device = open_stream(sd, "output", device, factory, platform=getattr(sd, "platform", sys.platform))
        self._new_resampler = lambda: LinearResampler(sample_rate, self.device.samplerate)
        self._rs = self._new_resampler()

    @property
    def playing(self) -> bool:
        with self._lock:
            return len(self._buf) > 0 or not self._q.empty()

    async def play(self, chunk: AudioChunk) -> None:
        if chunk.sample_rate != self.sample_rate:
            raise ValueError(f"chunk at {chunk.sample_rate} Hz, sink expects {self.sample_rate} Hz")
        self._q.put(self._rs(pcm16_to_f32(chunk.pcm)))
        await asyncio.sleep(0)

    async def stop(self) -> None:
        with self._lock:
            self._buf = np.zeros(0, dtype=np.float32)
            while not self._q.empty():
                self._q.get_nowait()
            self._rs = self._new_resampler()

    def close(self) -> None:
        self._stream.stop()
        self._stream.close()


class MicStream:
    """Microphone at the device's own rate and channels, delivered as 16 kHz
    mono float32 frames of ``frame`` samples on ``on_frame`` (called from the
    audio thread; use ``loop.call_soon_threadsafe`` inside it)."""

    def __init__(self, on_frame, frame: int = 512, device=None, target_rate: int = 16000, sd=None):
        if sd is None:
            import sounddevice as sd

        from .devices import LinearResampler, open_stream

        self._pending = np.zeros(0, dtype=np.float32)
        self._frame = frame
        rs_holder = {}

        def factory(choice):
            rs_holder["rs"] = LinearResampler(choice.samplerate, target_rate)

            def cb(indata, frames, time_info, status):  # audio thread
                mono = indata.mean(axis=1).astype(np.float32)
                self._pending = np.concatenate([self._pending, rs_holder["rs"](mono)])
                while len(self._pending) >= self._frame:
                    on_frame(self._pending[: self._frame].copy())
                    self._pending = self._pending[self._frame :]
            return cb

        self._stream, self.device = open_stream(sd, "input", device, factory, platform=getattr(sd, "platform", sys.platform))

    def close(self) -> None:
        self._stream.stop()
        self._stream.close()
