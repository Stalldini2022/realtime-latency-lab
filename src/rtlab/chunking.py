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

``max_second_words`` (staircase v2d) applies the same idea to the *second*
phrase. Weekend 2 found an audible pause after a capped first phrase: the
6-word first phrase plays in about 2 seconds, but the second phrase was a whole
long sentence that took longer than that to synthesize. A capped second phrase
(and a clause boundary allowed to end it) keeps the speaker fed.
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
    tokens: AsyncIterator[str], policy: Policy = "sentence", min_chars: int = 12, max_first_words: int | None = None,
    max_second_words: int | None = None,
) -> AsyncIterator[str]:
    buf = ""
    n = 0  # phrases emitted so far

    def cap_for(i: int) -> int | None:
        return max_first_words if i == 0 else max_second_words if i == 1 else None

    def enders_for(i: int) -> str:
        # Clause boundaries end the first phrase (v2), and the second one when it is capped (v2d).
        if policy == "clause" and (i == 0 or (i == 1 and max_second_words)):
            return CLAUSE_END
        return SENTENCE_END

    async for tok in tokens:
        buf += tok
        if policy == "full":
            continue
        while True:
            cut = _cut_index(buf, enders_for(n), min_chars)
            if cut is None and cap_for(n):
                cut = _word_cap_index(buf, cap_for(n))
            if cut is None:
                break
            phrase, buf = buf[:cut].strip(), buf[cut:]
            if phrase:
                n += 1
                yield phrase
    tail = buf.strip()
    if tail:
        yield tail
