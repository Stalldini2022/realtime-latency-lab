"""Turn LLM output into text a TTS model should actually say.

The weekend-1 replies contained markdown (**bold**, lists, headings) and
emoji. A TTS model either reads those symbols, skips them unpredictably, or
spends time on them. ``speakable`` strips them *without changing the words*,
so it can't change answer quality; making the model write shorter, plainer
answers is a separate (prompt) change that the LLM judge has to check.
"""

from __future__ import annotations

import re
import unicodedata

_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_MD_MARKS = re.compile(r"(\*\*|__|\*|`+|~~)")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s*", re.M)
_BULLET = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+", re.M)
_SPACES = re.compile(r"\s+")


def _is_symbol(ch: str) -> bool:
    cat = unicodedata.category(ch)
    # So = other symbols (emoji, dingbats), Sk/Cs/Cf cover modifiers and joiners
    return cat in ("So", "Sk", "Cs") or ch in ("\u200d", "\ufe0f")


def speakable(text: str) -> str:
    t = _MD_LINK.sub(r"\1", text)
    t = _HEADING.sub("", t)
    t = _BULLET.sub("", t)
    t = _MD_MARKS.sub("", t)
    t = "".join(ch for ch in t if not _is_symbol(ch))
    return _SPACES.sub(" ", t).strip()
