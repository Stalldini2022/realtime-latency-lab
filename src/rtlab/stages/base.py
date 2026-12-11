"""Interfaces every swappable stage implements.

The engine only talks to these Protocols, so swapping faster-whisper for another
STT, or llama.cpp for vLLM, means writing one small adapter class and nothing
else changes. Each method is async; streaming stages are async iterators so
the engine can start the next stage on the first piece of output.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import AsyncIterator, Protocol, runtime_checkable


@dataclass(frozen=True)
class AudioClip:
    """Mono PCM audio. ``pcm`` is 16-bit little-endian bytes."""

    pcm: bytes
    sample_rate: int = 16000
    clip_id: str | None = None
    # Ground truth transcript, used by fake STT and for WER scoring.
    reference_text: str | None = None

    @property
    def duration_s(self) -> float:
        return len(self.pcm) / 2 / self.sample_rate


@dataclass(frozen=True)
class AudioChunk:
    pcm: bytes
    sample_rate: int = 24000

    @property
    def duration_s(self) -> float:
        return len(self.pcm) / 2 / self.sample_rate


@runtime_checkable
class STT(Protocol):
    async def transcribe(self, clip: AudioClip) -> str: ...


@runtime_checkable
class LLM(Protocol):
    def stream(self, messages: list[dict]) -> AsyncIterator[str]:
        """Yield text pieces (tokens or small groups of tokens)."""
        ...


@runtime_checkable
class TTS(Protocol):
    def stream(self, text: str) -> AsyncIterator[AudioChunk]:
        """Yield audio chunks for ``text`` as soon as each is ready."""
        ...


@runtime_checkable
class OutputSink(Protocol):
    """Where audio (and later video) goes: speakers, a websocket, or a recorder."""

    async def play(self, chunk: AudioChunk) -> None:
        """Begin playing ``chunk``. Returns once it is queued/started, not finished."""
        ...

    async def stop(self) -> None:
        """Silence immediately and drop anything queued (barge-in)."""
        ...
