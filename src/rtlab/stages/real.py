"""Real stage adapters: faster-whisper STT, llama.cpp server LLM, Kokoro TTS.

Each heavy library is imported inside the constructor so the engine and tests
run without them installed.

Note on cancellation: STT and TTS inference run in a worker thread
(``asyncio.to_thread``) so they don't block the event loop. A thread can't be
interrupted mid-call, so on barge-in the *awaiting* task is cancelled
immediately (output goes silent) but the current STT call or TTS segment
finishes in the background. The LLM is different: closing the HTTP stream
makes llama-server stop generating for that request.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import AsyncIterator

import numpy as np

from ..audio.io import f32_to_pcm16, pcm16_to_f32
from .base import AudioChunk, AudioClip

log = logging.getLogger(__name__)


class FasterWhisperSTT:
    def __init__(self, model: str = "base.en", device: str = "cpu", compute_type: str = "int8", beam_size: int = 1, cpu_threads: int = 0):
        from faster_whisper import WhisperModel

        self.model_name = model
        self.beam_size = beam_size
        self.model = WhisperModel(model, device=device, compute_type=compute_type, cpu_threads=cpu_threads)

    def _run(self, audio: np.ndarray) -> str:
        segments, _info = self.model.transcribe(
            audio, language="en", beam_size=self.beam_size, vad_filter=False, condition_on_previous_text=False
        )
        return " ".join(s.text.strip() for s in segments).strip()

    async def transcribe(self, clip: AudioClip) -> str:
        if clip.sample_rate != 16000:
            raise ValueError("STT expects 16 kHz audio")
        return await asyncio.to_thread(self._run, pcm16_to_f32(clip.pcm))


class LlamaServerLLM:
    """Streams from llama.cpp's ``llama-server`` OpenAI-compatible endpoint.

    ``cache_prompt`` defaults to False so steps v0-v3 measure a cold prompt
    every turn; turning it on is staircase step v4.
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        max_tokens: int = 150,
        temperature: float = 0.0,
        seed: int = 0,
        cache_prompt: bool = False,
        timeout_s: float = 120.0,
        client=None,
    ):
        import httpx

        self.url = base_url.rstrip("/") + "/v1/chat/completions"
        self.base_url = base_url.rstrip("/")
        self.params = {"max_tokens": max_tokens, "temperature": temperature, "seed": seed, "cache_prompt": cache_prompt}
        self.client = client or httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=5.0))
        self.last_timings: dict | None = None

    async def model_info(self) -> dict:
        r = await self.client.get(self.base_url + "/v1/models")
        r.raise_for_status()
        return r.json()

    async def stream(self, messages: list[dict]) -> AsyncIterator[str]:
        body = {"messages": messages, "stream": True, **self.params}
        self.last_timings = None
        async with self.client.stream("POST", self.url, json=body) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                obj = json.loads(data)
                if "timings" in obj:
                    self.last_timings = obj["timings"]  # server-side prefill/decode stats
                for ch in obj.get("choices", []):
                    piece = (ch.get("delta") or {}).get("content")
                    if piece:
                        yield piece

    async def aclose(self) -> None:
        await self.client.aclose()


class KokoroTTS:
    """Kokoro-82M through the official ``kokoro`` package.

    ``espeak_fallback=False`` (default) keeps the pipeline permissive-only:
    out-of-dictionary words are handled without the GPL espeak-ng fallback.
    Each phrase is synthesized, then cut into ``chunk_ms`` pieces so the sink
    can start playing the first piece right away.
    """

    SAMPLE_RATE = 24000

    def __init__(self, voice: str = "af_heart", lang_code: str = "a", speed: float = 1.0, chunk_ms: int = 100, espeak_fallback: bool = False, device: str = "cpu", threads: int = 0):
        import torch
        from kokoro import KPipeline

        if threads > 0:
            torch.set_num_threads(threads)  # leave CPU cores for STT and llama-server
        self.threads = torch.get_num_threads()

        self.voice, self.speed, self.chunk_ms = voice, speed, chunk_ms
        self.pipeline = KPipeline(lang_code=lang_code, device=device)
        if not espeak_fallback and hasattr(self.pipeline, "g2p") and hasattr(self.pipeline.g2p, "fallback"):
            self.pipeline.g2p.fallback = None
        # Warm the voice so the first measured call doesn't include loading it.
        self.pipeline.load_voice(voice)
        # Steady-state real-time factor bookkeeping (processing s / audio s).
        self.proc_s = 0.0
        self.audio_s = 0.0

    def _synth(self, text: str) -> list[np.ndarray]:
        out = []
        for result in self.pipeline(text, voice=self.voice, speed=self.speed, split_pattern=None):
            audio = result.audio if hasattr(result, "audio") else result[2]
            if audio is not None:
                out.append(audio.detach().cpu().numpy().astype(np.float32) if hasattr(audio, "detach") else np.asarray(audio, dtype=np.float32))
        return out

    async def stream(self, text: str) -> AsyncIterator[AudioChunk]:
        import time

        t0 = time.perf_counter()
        segments = await asyncio.to_thread(self._synth, text)
        self.proc_s += time.perf_counter() - t0
        step = int(self.SAMPLE_RATE * self.chunk_ms / 1000)
        for seg in segments:
            self.audio_s += len(seg) / self.SAMPLE_RATE
            for i in range(0, len(seg), step):
                yield AudioChunk(pcm=f32_to_pcm16(seg[i : i + step]), sample_rate=self.SAMPLE_RATE)

    @property
    def rtf(self) -> float | None:
        return self.proc_s / self.audio_s if self.audio_s else None
