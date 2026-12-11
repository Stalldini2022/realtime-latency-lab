"""Split a stream of LLM tokens into phrases for TTS.

The chunking policy is one of the levers on the optimization staircase:

- ``full``     (v0): wait for the whole answer, then speak it.
- ``sentence`` (v1): speak each sentence as soon as it is complete.
- ``clause``   (v2): speak the first clause (up to a comma, etc.) as soon as
                     it is complete, then continue sentence by sentence.

Shorter first phrases mean the TTS starts sooner, but phrases that are too short
sound choppy, so we keep a minimum length.
"""

from __future__ import annotations

from typing import AsyncIterator, Literal

Policy = Literal["full", "sentence", "clause"]

SENTENCE_END = ".!?"
CLAUSE_END = ",;:" + SENTENCE_END


def _cut_index(buf: str, enders: str, min_chars: int) -> int | None:
    """Index just after the first boundary at or beyond ``min_chars`` whose
    punctuation is followed by whitespace (so '3.5' or 'e.g.x' don't split)."""
    for i, ch in enumerate(buf):
        if i + 1 < min_chars:
            continue
        if ch in enders and i + 1 < len(buf) and buf[i + 1].isspace():
            return i + 1
    return None


async def phrases(tokens: AsyncIterator[str], policy: Policy = "sentence", min_chars: int = 12) -> AsyncIterator[str]:
    buf = ""
    first = True
    async for tok in tokens:
        buf += tok
        if policy == "full":
            continue
        while True:
            enders = CLAUSE_END if (policy == "clause" and first) else SENTENCE_END
            cut = _cut_index(buf, enders, min_chars)
            if cut is None:
                break
            phrase, buf = buf[:cut].strip(), buf[cut:]
            if phrase:
                first = False
                yield phrase
    tail = buf.strip()
    if tail:
        yield tail
