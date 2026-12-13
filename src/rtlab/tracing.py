"""Per-turn tracing: timestamps for every pipeline stage.

Every conversational turn gets a ``TurnTrace``. Stages call ``trace.mark(name)``
the first time something happens (e.g. the first LLM token). Marks use a
monotonic clock (``time.perf_counter_ns``) so they are immune to wall-clock
changes, and every latency is measured relative to ``vad_end``: the moment we
decided the user finished speaking.

The canonical waterfall order is ``WATERFALL``. Marks not in that list are kept
too (e.g. ``barge_in_detected``) and show up in the raw JSONL.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable

Clock = Callable[[], int]  # returns nanoseconds

# Ordered stages of the latency waterfall. "first_output" is whichever of
# first audio played / first video frame reaches the user first.
VAD_END = "vad_end"
STT_FINAL = "stt_final"
LLM_FIRST_TOKEN = "llm_first_token"
LLM_FIRST_PHRASE = "llm_first_phrase"  # chunker released the first phrase to TTS
TTS_FIRST_AUDIO = "tts_first_audio"
VIDEO_FIRST_FRAME = "video_first_frame"
FIRST_OUTPUT = "first_output"
LLM_DONE = "llm_done"
TURN_DONE = "turn_done"
BARGE_IN_ONSET = "barge_in_onset"  # the interrupting speech actually starts (scripted barge-in clips)
BARGE_IN_DETECTED = "barge_in_detected"
BARGE_IN_SILENCED = "barge_in_silenced"

WATERFALL = [VAD_END, STT_FINAL, LLM_FIRST_TOKEN, LLM_FIRST_PHRASE, TTS_FIRST_AUDIO, VIDEO_FIRST_FRAME, FIRST_OUTPUT]


@dataclass
class TurnTrace:
    run_id: str
    turn_id: str
    clip_id: str | None = None
    marks_ns: dict[str, int] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    cancelled: bool = False
    _clock: Clock = field(default=time.perf_counter_ns, repr=False, compare=False)

    def mark(self, name: str, t_ns: int | None = None) -> bool:
        """Record ``name`` once. Later calls with the same name are ignored, so
        stages can call ``mark`` on every chunk and only the first one counts.
        Returns True if this call recorded the mark."""
        if name in self.marks_ns:
            return False
        self.marks_ns[name] = self._clock() if t_ns is None else t_ns
        return True

    def ms_since(self, name: str, origin: str = VAD_END) -> float | None:
        """Milliseconds from ``origin`` to ``name`` or None if either is missing."""
        if name not in self.marks_ns or origin not in self.marks_ns:
            return None
        return (self.marks_ns[name] - self.marks_ns[origin]) / 1e6

    @property
    def ttfo_ms(self) -> float | None:
        """Time to first output: end of user speech -> first thing the user perceives."""
        return self.ms_since(FIRST_OUTPUT)

    @property
    def interrupt_reaction_ms(self) -> float | None:
        """Barge-in detected -> system output silenced."""
        return self.ms_since(BARGE_IN_SILENCED, origin=BARGE_IN_DETECTED)

    def waterfall_ms(self) -> dict[str, float]:
        """Offsets (ms from vad_end) for every waterfall mark present, in order."""
        out = {}
        for name in WATERFALL:
            v = self.ms_since(name)
            if v is not None:
                out[name] = v
        return out

    def stage_durations_ms(self) -> dict[str, float]:
        """Time spent *between* consecutive waterfall marks that are present.
        e.g. ``stt`` = stt_final - vad_end, ``llm_ttft`` = llm_first_token - stt_final.

        Traces recorded before ``llm_first_phrase`` existed (weekend 1) have no
        ``first_phrase`` stage, so their ``tts_ttfa`` includes waiting for the
        first phrase's tokens. From weekend 2 on, ``tts_ttfa`` is synthesis only."""
        names = {
            STT_FINAL: "stt",
            LLM_FIRST_TOKEN: "llm_ttft",
            LLM_FIRST_PHRASE: "first_phrase",
            TTS_FIRST_AUDIO: "tts_ttfa",
            VIDEO_FIRST_FRAME: "video_ttff",
            FIRST_OUTPUT: "output",
        }
        out: dict[str, float] = {}
        prev = VAD_END if VAD_END in self.marks_ns else None
        for name in WATERFALL[1:]:
            if name not in self.marks_ns or prev is None:
                continue
            out[names[name]] = (self.marks_ns[name] - self.marks_ns[prev]) / 1e6
            prev = name
        return out

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("_clock", None)
        d["derived"] = {
            "ttfo_ms": self.ttfo_ms,
            "interrupt_reaction_ms": self.interrupt_reaction_ms,
            "waterfall_ms": self.waterfall_ms(),
            "stages_ms": self.stage_durations_ms(),
        }
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "TurnTrace":
        return cls(
            run_id=d["run_id"],
            turn_id=d["turn_id"],
            clip_id=d.get("clip_id"),
            marks_ns=dict(d.get("marks_ns", {})),
            meta=dict(d.get("meta", {})),
            cancelled=bool(d.get("cancelled", False)),
        )


class Tracer:
    """Creates and collects TurnTraces for one run."""

    def __init__(self, run_id: str | None = None, clock: Clock = time.perf_counter_ns, meta: dict | None = None):
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.clock = clock
        self.meta = meta or {}
        self.turns: list[TurnTrace] = []

    def new_turn(self, clip_id: str | None = None, **meta) -> TurnTrace:
        t = TurnTrace(
            run_id=self.run_id,
            turn_id=f"{self.run_id}-{len(self.turns):04d}",
            clip_id=clip_id,
            meta=meta,
            _clock=self.clock,
        )
        self.turns.append(t)
        return t

    def write_jsonl(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for t in self.turns:
                f.write(json.dumps(t.to_dict()) + "\n")
        return path


def read_jsonl(paths: Iterable[str | Path]) -> list[TurnTrace]:
    traces: list[TurnTrace] = []
    for p in paths:
        with Path(p).open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    traces.append(TurnTrace.from_dict(json.loads(line)))
    return traces
