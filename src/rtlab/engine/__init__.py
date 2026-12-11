from .engine import Engine, EngineConfig
from .states import InvalidTransition, State

STAIRCASE = {
    "v0": EngineConfig(chunk_policy="full", stream_tts=False, label="v0"),
    "v1": EngineConfig(chunk_policy="sentence", stream_tts=True, label="v1"),
    "v2": EngineConfig(chunk_policy="clause", stream_tts=True, label="v2"),
}

__all__ = ["Engine", "EngineConfig", "State", "InvalidTransition", "STAIRCASE"]
