"""Voice activity detection and end-of-turn detection (Silero VAD).

Silero VAD scores 32 ms frames (512 samples at 16 kHz) with a speech
probability. ``EndOfTurnDetector`` turns those scores into two events:

- ``speech_start``: the user began talking (also the barge-in signal);
- ``turn_end``: the user has been silent for ``hangover_ms``.

The hangover is a direct latency cost: the user waits that long before the
system even knows it may answer. It is reported separately from TTFO, because
TTFO's clock starts at ``turn_end``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 16000
FRAME = 512  # samples per VAD frame at 16 kHz (32 ms)


def load_model():
    """Load the official Silero VAD model (ONNX runtime). Imported lazily so
    the engine and tests don't need it installed."""
    from silero_vad import load_silero_vad

    return load_silero_vad(onnx=True)


class SileroScorer:
    """Stateful frame scorer: call ``score(frame)`` with consecutive 512-sample
    float32 frames; call ``reset()`` between independent clips."""

    def __init__(self, model=None):
        import torch  # silero_vad depends on torch

        self._torch = torch
        self.model = model or load_model()

    def reset(self) -> None:
        self.model.reset_states()

    def score(self, frame: np.ndarray) -> float:
        t = self._torch.from_numpy(np.ascontiguousarray(frame, dtype=np.float32))
        return float(self.model(t, SAMPLE_RATE).item())


@dataclass
class VADEvent:
    kind: str  # "speech_start" | "turn_end"
    sample: int  # sample index in the stream where it was decided


class EndOfTurnDetector:
    """Hysteresis on top of frame probabilities.

    speech starts after ``min_speech_ms`` of frames above ``threshold``;
    the turn ends after ``hangover_ms`` of frames below ``threshold - 0.15``.
    """

    def __init__(self, scorer, threshold: float = 0.5, hangover_ms: int = 400, min_speech_ms: int = 96):
        self.scorer = scorer
        self.threshold = threshold
        self.off_threshold = max(0.01, threshold - 0.15)
        self.hangover_frames = max(1, round(hangover_ms / (FRAME * 1000 / SAMPLE_RATE)))
        self.min_speech_frames = max(1, round(min_speech_ms / (FRAME * 1000 / SAMPLE_RATE)))
        self.hangover_ms = hangover_ms
        self.reset()

    def reset(self) -> None:
        if hasattr(self.scorer, "reset"):
            self.scorer.reset()
        self.in_speech = False
        self._above = 0
        self._below = 0
        self._pos = 0
        self.speech_start_sample: int | None = None

    def feed(self, frame: np.ndarray) -> VADEvent | None:
        """Feed one 512-sample float32 frame; maybe return an event."""
        p = self.scorer.score(frame)
        self._pos += len(frame)
        if not self.in_speech:
            self._above = self._above + 1 if p >= self.threshold else 0
            if self._above >= self.min_speech_frames:
                self.in_speech = True
                self._below = 0
                self.speech_start_sample = self._pos - self._above * FRAME
                return VADEvent("speech_start", self._pos)
        else:
            self._below = self._below + 1 if p < self.off_threshold else 0
            if self._below >= self.hangover_frames:
                self.in_speech = False
                self._above = 0
                return VADEvent("turn_end", self._pos)
        return None


def frames(pcm_f32: np.ndarray):
    """Yield consecutive 512-sample frames, zero-padding the last one."""
    n = len(pcm_f32)
    for i in range(0, n, FRAME):
        f = pcm_f32[i : i + FRAME]
        if len(f) < FRAME:
            f = np.pad(f, (0, FRAME - len(f)))
        yield f


def find_turn(detector: EndOfTurnDetector, pcm_f32: np.ndarray) -> tuple[int, int] | None:
    """Offline helper for recorded clips: (speech_start_sample, turn_end_sample)
    of the first complete turn, or None. Silence is appended so a clip that
    ends right after speech still produces a turn end."""
    detector.reset()
    tail = np.zeros(SAMPLE_RATE * 2, dtype=np.float32)
    start = None
    for f in frames(np.concatenate([pcm_f32, tail])):
        ev = detector.feed(f)
        if ev and ev.kind == "speech_start" and start is None:
            start = detector.speech_start_sample
        elif ev and ev.kind == "turn_end" and start is not None:
            return start, ev.sample
    return None
