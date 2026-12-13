"""Deterministic fake stages.

They sleep for configured amounts of time instead of running models. Uses:
- unit tests for the engine's state machine (turn-taking, barge-in, cancel);
- a "dry run" that exercises the tracing and reporting code end to end.

Numbers produced with fake stages are SYNTHETIC. They show the plumbing works;
they are never benchmark results and never go in the README.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import AsyncIterator

from .base import AudioChunk, AudioClip


@dataclass
class FakeSTT:
    delay_s: float = 0.05
    calls: int = 0

    async def transcribe(self, clip: AudioClip) -> str:
        self.calls += 1
        await asyncio.sleep(self.delay_s)
        return clip.reference_text or ""


@dataclass
class FakeLLM:
    """Streams a fixed reply word by word."""

    reply: str = "Sure, I can help with that. Here is a short answer for you."
    first_token_delay_s: float = 0.08
    per_token_delay_s: float = 0.01
    # Tests: after yielding ``hold_after`` tokens, block until cancelled. This
    # makes "the model is still generating" deterministic instead of relying on
    # sleep timing (Windows timers tick every ~15 ms). None = never hold.
    hold_after: int | None = None
    started: int = 0
    cancelled: int = 0

    async def stream(self, messages: list[dict]) -> AsyncIterator[str]:
        self.started += 1
        try:
            if self.hold_after == 0:
                await asyncio.Event().wait()
            await asyncio.sleep(self.first_token_delay_s)
            words = self.reply.split(" ")
            for i, w in enumerate(words):
                yield w if i == 0 else " " + w
                if self.hold_after is not None and i + 1 >= self.hold_after:
                    await asyncio.Event().wait()
                await asyncio.sleep(self.per_token_delay_s)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise


@dataclass
class FakeTTS:
    """Produces ``chunks_per_phrase`` chunks of silence per phrase."""

    first_chunk_delay_s: float = 0.04
    per_chunk_delay_s: float = 0.01
    chunks_per_phrase: int = 3
    chunk_ms: int = 100
    sample_rate: int = 24000
    phrases: list[str] = field(default_factory=list)

    async def stream(self, text: str) -> AsyncIterator[AudioChunk]:
        self.phrases.append(text)
        n_bytes = int(self.sample_rate * self.chunk_ms / 1000) * 2
        await asyncio.sleep(self.first_chunk_delay_s)
        for i in range(self.chunks_per_phrase):
            if i:
                await asyncio.sleep(self.per_chunk_delay_s)
            yield AudioChunk(pcm=b"\x00" * n_bytes, sample_rate=self.sample_rate)


@dataclass
class RecordingSink:
    """Pretends to play audio: records chunks, can be stopped.

    With ``pace > 0`` it simulates a real speaker by blocking for
    ``chunk duration * pace`` per chunk (1.0 = real time), which is what keeps a
    real pipeline in the SPEAKING state long enough to be interrupted."""

    played: list[AudioChunk] = field(default_factory=list)
    stops: int = 0
    pace: float = 0.0

    async def play(self, chunk: AudioChunk) -> None:
        self.played.append(chunk)
        if self.pace > 0:
            await asyncio.sleep(chunk.duration_s * self.pace)

    async def stop(self) -> None:
        self.stops += 1


class BufferedSink:
    """Pretends to be a real speaker, the way ``SpeakerSink`` behaves in live mode.

    ``play`` queues audio and returns at once; a virtual clock tracks when the
    queued audio would finish. So the engine can synthesize the next phrase
    *while* the current one plays, exactly like live mode. (``RecordingSink``
    with ``pace`` blocks during playback instead, which makes TTS wait for the
    speaker and invents pauses between phrases that live mode doesn't have.)

    ``playing`` is True while queued audio is still "audible"; ``stop`` cuts it.
    ``drain`` waits until everything queued has played.
    """

    def __init__(self, clock=None, sleep=None):
        import time

        self._clock = clock or time.perf_counter
        self._sleep = sleep or asyncio.sleep
        self.played: list[AudioChunk] = []
        self.stops = 0
        self._end = 0.0  # clock time when queued audio finishes
        self.cut_s = 0.0  # audio that was queued but never heard (barge-ins)

    @property
    def playing(self) -> bool:
        return self._clock() < self._end

    async def play(self, chunk: AudioChunk) -> None:
        self.played.append(chunk)
        self._end = max(self._end, self._clock()) + chunk.duration_s
        await asyncio.sleep(0)

    async def stop(self) -> None:
        self.stops += 1
        now = self._clock()
        if self._end > now:
            self.cut_s += self._end - now
        self._end = now

    async def drain(self) -> None:
        left = self._end - self._clock()
        if left > 0:
            await self._sleep(left)
