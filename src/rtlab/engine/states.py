"""Turn-taking states and the transitions allowed between them.

    LISTENING ──speech start──▶ USER_SPEAKING ──end of turn──▶ THINKING
        ▲                              ▲                          │ first audio out
        │ reply finished               │ speech start             ▼
        └──────────── SPEAKING ◀───────┼──────────────────────────┘
                          │            │
                          └─barge-in──▶ INTERRUPTED

Anything not in ``ALLOWED`` is a bug, and ``check_transition`` raises so the
tests catch it immediately.
"""

from __future__ import annotations

from enum import Enum, auto


class State(Enum):
    LISTENING = auto()      # nobody talking; waiting for the user
    USER_SPEAKING = auto()  # VAD hears the user
    THINKING = auto()       # user finished; STT/LLM/TTS working, nothing audible yet
    SPEAKING = auto()       # system output is audible
    INTERRUPTED = auto()    # user barged in; in-flight work cancelled, output silenced


ALLOWED: dict[State, set[State]] = {
    State.LISTENING: {State.USER_SPEAKING, State.THINKING},
    State.USER_SPEAKING: {State.THINKING, State.LISTENING},
    State.THINKING: {State.SPEAKING, State.INTERRUPTED, State.LISTENING},
    State.SPEAKING: {State.LISTENING, State.INTERRUPTED},
    State.INTERRUPTED: {State.USER_SPEAKING, State.THINKING},
}


class InvalidTransition(RuntimeError):
    pass


def check_transition(old: State, new: State) -> None:
    if new not in ALLOWED[old]:
        raise InvalidTransition(f"{old.name} -> {new.name} is not allowed")
