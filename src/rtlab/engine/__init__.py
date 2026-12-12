from .engine import Engine, EngineConfig
from .states import InvalidTransition, State

STAIRCASE = {
    "v0": EngineConfig(chunk_policy="full", stream_tts=False, label="v0"),
    "v1": EngineConfig(chunk_policy="sentence", stream_tts=True, label="v1"),
    "v2": EngineConfig(chunk_policy="clause", stream_tts=True, label="v2"),
    # Weekend 2 sub-steps, one change each on top of v2:
    "v2a": EngineConfig(chunk_policy="clause", stream_tts=True, speakable=True, label="v2a"),
    "v2b": EngineConfig(chunk_policy="clause", stream_tts=True, speakable=True, max_first_words=6, label="v2b"),
}

__all__ = ["Engine", "EngineConfig", "State", "InvalidTransition", "STAIRCASE"]
