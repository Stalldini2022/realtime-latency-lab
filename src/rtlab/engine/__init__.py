from .engine import Engine, EngineConfig
from .states import InvalidTransition, State

# Weekend 3 (v3): a system prompt written for speech. Shorter replies mean less
# to synthesize and less waiting before the user can talk again. Whether they
# are still *good* answers is what the LLM judge checks.
SPOKEN_SHORT_PROMPT = (
    "You are a friendly voice assistant. Everything you write is read aloud. "
    "Answer in one to three short sentences, under about 40 words, unless the user asks for more detail. "
    "Start with the direct answer. Use plain spoken words: no lists, markdown, emoji, or symbols."
)

_V2B = dict(chunk_policy="clause", stream_tts=True, speakable=True, max_first_words=6)

STAIRCASE = {
    "v0": EngineConfig(chunk_policy="full", stream_tts=False, label="v0"),
    "v1": EngineConfig(chunk_policy="sentence", stream_tts=True, label="v1"),
    "v2": EngineConfig(chunk_policy="clause", stream_tts=True, label="v2"),
    # Weekend 2 sub-steps, one change each on top of v2:
    "v2a": EngineConfig(chunk_policy="clause", stream_tts=True, speakable=True, label="v2a"),
    "v2b": EngineConfig(**_V2B, label="v2b"),
    # Weekend 3. v2c = v2b plus weekend 2's winning *stage* settings (see profiles.py)
    # and block history trimming, so the prompt cache survives long conversations.
    "v2c": EngineConfig(**_V2B, history_trim="block", label="v2c"),
    # v2d: also cap the second phrase (the audible pause after the first phrase).
    "v2d": EngineConfig(**_V2B, history_trim="block", max_second_words=12, label="v2d"),
    # v3: v2d with a system prompt written for speech (short answers).
    "v3": EngineConfig(**_V2B, history_trim="block", max_second_words=12, system_prompt=SPOKEN_SHORT_PROMPT, label="v3"),
}

__all__ = ["Engine", "EngineConfig", "State", "InvalidTransition", "STAIRCASE", "SPOKEN_SHORT_PROMPT"]
