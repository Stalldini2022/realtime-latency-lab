"""Split a stream of LLM tokens into phrases for TTS.

The chunking policy is one of the levers on the optimization staircase:

- ``full``     (v0): wait for the whole answer, then speak it.
- ``sentence`` (v1): speak each sentence as soon as it is complete.
- ``clause``   (v2): speak the first clause (up to a comma, etc.) as soon as
                     it is complete, then continue sentence by sentence.

Shorter first phrases mean the TTS starts sooner, but phrases that are too short
sound choppy, so we keep a minimum length.

``max_first_words`` (staircase v2b) caps the *first* phrase: if no clause
boundary has appeared after that many words, cut at the word boundary anyway.
Kokoro synthesizes a whole phrase at once, so its first-audio time grows with
the first phrase's length. The cost: a cut mid-clause can sound less natural.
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


def _word_cap_index(buf: str, max_words: int) -> int | None:
    """Index just after the ``max_words``-th word, but only once the next word
    has started (so we never cut inside a word that is still streaming)."""
    words = 0
    in_word = False
    for i, ch in enumerate(buf):
        if ch.isspace():
            if in_word:
                words += 1
                in_word = False
                if words == max_words:
                    rest = buf[i:]
                    return i if rest.strip() else None
        else:
            in_word = True
    return None


async def phrases(
    tokens: AsyncIterator[str], policy: Policy = "sentence", min_chars: int = 12, max_first_words: int | None = None
) -> AsyncIterator[str]:
    buf = ""
    first = True
    async for tok in tokens:
        buf += tok
        if policy == "full":
            continue
        if first and max_first_words:
            enders = CLAUSE_END if policy == "clause" else SENTENCE_END
            if _cut_index(buf, enders, min_chars) is None:
                cap = _word_cap_index(buf, max_first_words)
                if cap is not None:
                    phrase, buf = buf[:cap].strip(), buf[cap:]
                    if phrase:
                        first = False
                        yield phrase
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
