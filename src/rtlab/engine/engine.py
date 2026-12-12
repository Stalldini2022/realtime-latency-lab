"""The asyncio conversation engine.

It owns the turn-taking state machine and runs one response pipeline per user
turn:  STT -> LLM (streaming) -> phrase chunker -> TTS (streaming) -> output.

Full duplex: while the system is thinking or speaking, the microphone side can
still report ``on_speech_start``. That is a barge-in: we cancel every in-flight
task for the turn (LLM generation, TTS synthesis), silence the output, and
go back to listening. The time from detecting the barge-in to silence is
recorded as the interruption reaction time.

Events come from outside (a VAD on a live mic, or a test-clip player), which
keeps the engine testable with fake stages and no audio hardware.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from dataclasses import dataclass, field

from .. import tracing as tr
from ..chunking import Policy, phrases
from ..speakable import speakable
from ..stages.base import LLM, STT, TTS, AudioChunk, AudioClip, OutputSink
from .states import State, check_transition

log = logging.getLogger(__name__)

_DONE = object()  # sentinel on the phrase queue


@dataclass
class EngineConfig:
    """Knobs that define a staircase step.

    v0: EngineConfig(chunk_policy="full", stream_tts=False)
    v1: EngineConfig(chunk_policy="sentence", stream_tts=True)
    v2: EngineConfig(chunk_policy="clause", stream_tts=True)
    """

    chunk_policy: Policy = "sentence"
    stream_tts: bool = True  # play each TTS chunk as it arrives vs. after the whole phrase
    min_phrase_chars: int = 12
    max_first_words: int | None = None  # v2b: cap the first phrase's length
    speakable: bool = False  # v2a: strip markdown/emoji before TTS
    system_prompt: str = "You are a helpful voice assistant. Answer briefly and conversationally."
    max_history_turns: int = 8
    label: str = "custom"


@dataclass
class _TurnState:
    trace: tr.TurnTrace
    spoken_phrases: list[str] = field(default_factory=list)
    reply_text: str = ""


class Engine:
    def __init__(
        self,
        stt: STT,
        llm: LLM,
        tts: TTS,
        sink: OutputSink,
        tracer: tr.Tracer,
        config: EngineConfig | None = None,
    ):
        self.stt, self.llm, self.tts, self.sink = stt, llm, tts, sink
        self.tracer = tracer
        self.config = config or EngineConfig()
        self.state = State.LISTENING
        self.transitions: list[tuple[State, State]] = []
        self.history: list[dict] = []
        self._task: asyncio.Task | None = None
        self._turn: _TurnState | None = None

    # ------------------------------------------------------------------ state
    def _set(self, new: State) -> None:
        if new == self.state:
            return
        check_transition(self.state, new)
        self.transitions.append((self.state, new))
        log.debug("state %s -> %s", self.state.name, new.name)
        self.state = new

    # ----------------------------------------------------------------- events
    async def on_speech_start(self) -> None:
        """VAD says the user started talking."""
        if self.state in (State.THINKING, State.SPEAKING):
            await self._barge_in()
        self._set(State.USER_SPEAKING)

    async def on_turn_end(self, clip: AudioClip, vad_end_ns: int | None = None) -> tr.TurnTrace:
        """VAD / end-of-turn detector says the user finished. Starts the response
        pipeline in the background and returns its trace immediately."""
        if self.state in (State.THINKING, State.SPEAKING):
            # A new turn arrived without a speech-start event: treat as barge-in.
            await self._barge_in()
        trace = self.tracer.new_turn(clip_id=clip.clip_id, config=self.config.label)
        trace.mark(tr.VAD_END, vad_end_ns)
        self._turn = _TurnState(trace=trace)
        self._set(State.THINKING)
        self._task = asyncio.create_task(self._run_turn(clip, self._turn), name=f"turn-{trace.turn_id}")
        return trace

    @property
    def current_task(self) -> asyncio.Task | None:
        return self._task

    async def wait_turn(self) -> None:
        """Wait for the current turn's pipeline to finish (or be cancelled)."""
        if self._task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await self._task

    async def shutdown(self) -> None:
        """Cancel any running turn (at whatever stage it is, including before
        the LLM has started), silence output, and go back to LISTENING."""
        if self._task and not self._task.done():
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
            if self._turn is not None:
                self._turn.trace.cancelled = True
            await self.sink.stop()
        if self.state in (State.THINKING, State.SPEAKING):
            self._set(State.LISTENING)

    # --------------------------------------------------------------- barge-in
    async def _barge_in(self) -> None:
        turn, task = self._turn, self._task
        if turn is None or task is None:
            return
        turn.trace.mark(tr.BARGE_IN_DETECTED)
        if not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        await self.sink.stop()
        turn.trace.mark(tr.BARGE_IN_SILENCED)
        turn.trace.cancelled = True
        # Remember only what the user actually heard, so the next reply has
        # honest context ("I was cut off after ...").
        heard = " ".join(turn.spoken_phrases)
        if heard:
            self._remember("assistant", heard + " [interrupted]")
        self._set(State.INTERRUPTED)

    # --------------------------------------------------------------- pipeline
    def _remember(self, role: str, content: str) -> None:
        self.history.append({"role": role, "content": content})
        keep = self.config.max_history_turns * 2
        if len(self.history) > keep:
            self.history = self.history[-keep:]

    async def _run_turn(self, clip: AudioClip, turn: _TurnState) -> None:
        trace = turn.trace
        producer: asyncio.Task | None = None
        try:
            text = await self.stt.transcribe(clip)
            trace.mark(tr.STT_FINAL)
            trace.meta["transcript"] = text
            self._remember("user", text)
            messages = [{"role": "system", "content": self.config.system_prompt}, *self.history]

            # Producer: LLM tokens -> phrases -> queue. Runs ahead of TTS so the
            # model keeps generating while earlier phrases are being spoken.
            queue: asyncio.Queue = asyncio.Queue()
            producer = asyncio.create_task(self._produce(messages, queue, turn))

            while True:
                item = await queue.get()
                if item is _DONE:
                    break
                if isinstance(item, BaseException):
                    raise item
                await self._speak(item, trace)
                turn.spoken_phrases.append(item)

            await producer
            trace.mark(tr.TURN_DONE)
            self._remember("assistant", turn.reply_text.strip())
            self._set(State.LISTENING)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - recorded, then re-raised to wait_turn
            trace.meta["error"] = repr(e)
            log.exception("turn %s failed", trace.turn_id)
            self._set(State.LISTENING)
            raise
        finally:
            if producer is not None and not producer.done():
                producer.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await producer

    async def _produce(self, messages: list[dict], queue: asyncio.Queue, turn: _TurnState) -> None:
        trace = turn.trace

        async def tokens():
            async for tok in self.llm.stream(messages):
                trace.mark(tr.LLM_FIRST_TOKEN)
                turn.reply_text += tok
                yield tok
            trace.mark(tr.LLM_DONE)

        try:
            async for phrase in phrases(tokens(), self.config.chunk_policy, self.config.min_phrase_chars, self.config.max_first_words):
                if self.config.speakable:
                    phrase = speakable(phrase)
                    if not phrase:
                        continue
                trace.mark(tr.LLM_FIRST_PHRASE)
                await queue.put(phrase)
            await queue.put(_DONE)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - forwarded to the consumer
            await queue.put(e)

    async def _speak(self, phrase: str, trace: tr.TurnTrace) -> None:
        if self.config.stream_tts:
            async for chunk in self.tts.stream(phrase):
                trace.mark(tr.TTS_FIRST_AUDIO)
                await self._emit(chunk, trace)
        else:
            chunks: list[AudioChunk] = []
            async for chunk in self.tts.stream(phrase):
                trace.mark(tr.TTS_FIRST_AUDIO)
                chunks.append(chunk)
            for chunk in chunks:
                await self._emit(chunk, trace)

    async def _emit(self, chunk: AudioChunk, trace: tr.TurnTrace) -> None:
        # Mark *before* handing the chunk over: the moment playback starts is
        # what the user perceives, not when the sink finishes with it.
        if trace.mark(tr.FIRST_OUTPUT):
            self._set(State.SPEAKING)
        await self.sink.play(chunk)
