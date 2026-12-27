"""Where timed tokens are cut into subtitles: only at natural cues, never by a number of characters or a duration.

  1. a sentence-end mark (。？！… ．.?!) between two spoken tokens;
  2. a silence of at least 0.6 s between them;
  3. a 、 (or another closing mark), or a space between Japanese characters, with a silence of at least 0.4 s.

About 600 ms is the silence at a strong clause boundary in spontaneous Japanese and about 400 ms at a weak one
(Watanabe, Kashiwagi & Maekawa 2015, Corpus of Spontaneous Japanese). A subtitle starts at its first spoken token and
ends where its last one ends, not where the mark after it ends. From WhisperJAV's CrispASR pipelines (the "tokens" rule).
"""

import unicodedata
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

Subtitle = Tuple[str, float, float]  # text, start, end

SENTENCE_END_MARKS = frozenset("。？！…．.?!")
# Cue 2: a cut at a silence of at least this.
PAUSE_CUT_S = 0.6
# Cue 3: a cut at a weak mark followed by a silence of at least this.
WEAK_MARK_PAUSE_S = 0.4
# The shortest subtitle when a stretch's end is not after its start: a display repair, never a cut.
MIN_DISPLAY_S = 0.1

_CLOSING_CATEGORIES = frozenset({"Po", "Pe", "Pf"})
# Marks of those categories that sit inside words, or open as often as they close.
_INSIDE_WORDS = frozenset("・･'\"＇＂’")


def is_closing_mark(ch: str) -> bool:
    """A punctuation mark a subtitle may end with: category Po, Pe or Pf, except the marks that sit
    inside words (・ in ジョン・スミス, the apostrophe in CAN'T, straight quotes)."""
    return unicodedata.category(ch) in _CLOSING_CATEGORIES and ch not in _INSIDE_WORDS


def _is_opening(ch: str) -> bool:
    return unicodedata.category(ch) in ("Ps", "Pi")


def is_japanese_char(ch: str) -> bool:
    """Hiragana, katakana (full and half width), kanji, the iteration mark and the long-vowel mark."""
    o = ord(ch)
    return (0x3040 <= o <= 0x30FF or 0x3400 <= o <= 0x4DBF or 0x4E00 <= o <= 0x9FFF
            or 0xF900 <= o <= 0xFAFF or 0xFF66 <= o <= 0xFF9F or ch in "々〆ヶ")


# Kinds of unit
SPOKEN = "spoken"
END_MARK = "end"     # a sentence-end mark, with any closing marks beside it
WEAK_MARK = "weak"   # another closing mark (、), or a space between Japanese characters
OPEN_MARK = "open"   # an opening bracket or quote: text that belongs to what follows
SPACE = "space"      # a space that is part of the text (between Latin words), not a cue


@dataclass
class _Unit:
    text: str
    start: float
    end: float
    kind: str


def _is_mark_char(ch: str) -> bool:
    """A mark: a sentence-end mark, a mark a subtitle may end with
    (is_closing_mark: 、，」 and the like), or an opening bracket or quote. Anything else -- ・ in ジョン・スミス,
    〜, a hyphen, a straight quote -- is part of the spoken text and never a cue."""
    return ch in SENTENCE_END_MARKS or is_closing_mark(ch) or _is_opening(ch)


def _mark_kind(text: str) -> str:
    chars = [c for c in text if not c.isspace()]
    if any(c in SENTENCE_END_MARKS for c in chars):
        return END_MARK
    if chars and all(_is_opening(c) for c in chars):
        return OPEN_MARK
    return WEAK_MARK


def _split_marks(text: str, start: float, end: float) -> List[_Unit]:
    """One timed piece of text as units: leading opening marks, the spoken part with the piece's times,
    trailing marks as zero-length units at the piece's end. A piece that is only marks is one mark unit."""
    core = text.strip()
    if not core:
        return []
    if all(_is_mark_char(c) or c.isspace() for c in core):
        return [_Unit(core, start, end, _mark_kind(core))]
    head = 0
    while head < len(core) and _is_opening(core[head]):
        head += 1
    tail = len(core)
    while tail > head and _is_mark_char(core[tail - 1]) and not _is_opening(core[tail - 1]):
        tail -= 1
    units = []
    if head:
        units.append(_Unit(core[:head], start, start, OPEN_MARK))
    units.append(_Unit(core[head:tail], start, end, SPOKEN))
    if tail < len(core):
        units.append(_Unit(core[tail:], end, end, _mark_kind(core[tail:])))
    return units


def _last_char(units: List[_Unit]) -> str:
    for u in reversed(units):
        if u.text:
            return u.text[-1]
    return ""


def _is_latin_or_digit(ch: str) -> bool:
    return ch.isascii() and ch.isalnum()


def _space_unit(units: List[_Unit], space: str, at: float, next_text: str) -> Optional[_Unit]:
    """The unit for a space in the text before ``next_text``: a cue between two Japanese characters
    (cue 3), part of the text next to a Latin letter or a digit, nothing at the start of the group."""
    if not units or not next_text:
        return None
    prev, nxt = _last_char(units), next_text[0]
    if is_japanese_char(prev) and is_japanese_char(nxt):
        return _Unit(space, at, at, WEAK_MARK)
    if _is_latin_or_digit(prev) or _is_latin_or_digit(nxt):
        return _Unit(" ", at, at, SPACE)
    return None


def _units(tokens: Sequence) -> List[_Unit]:
    """The tokens (text, start, end) as units, in order."""
    units: List[_Unit] = []
    pending: Optional[Tuple[str, float]] = None  # a space, waiting for the text after it
    for token in tokens:
        raw, body = token.text, token.text.strip()
        if not body:
            if units and pending is None:
                pending = ("　" if "　" in raw else " ", float(token.start))
            continue
        if pending is None and raw[:1].isspace():
            pending = ("　" if "　" in raw[:len(raw) - len(raw.lstrip())] else " ", float(token.start))
        if pending is not None:
            space = _space_unit(units, pending[0], pending[1], body)
            if space is not None:
                units.append(space)
            pending = None
        units.extend(_split_marks(body, float(token.start), float(token.end)))
        if raw[-1:].isspace():
            pending = (" ", float(token.end))
    return units


def _clean_times(units: List[_Unit], duration: float) -> None:
    """Clamp to the film; spoken starts non-decreasing; no spoken unit ends after the next starts."""
    for unit in units:
        unit.start = min(max(unit.start, 0.0), duration)
        unit.end = min(max(unit.end, 0.0), duration)
    spoken = [unit for unit in units if unit.kind == SPOKEN]
    previous = 0.0
    for unit in spoken:
        unit.start = max(unit.start, previous)
        unit.end = max(unit.end, unit.start)
        previous = unit.start
    for a, b in zip(spoken, spoken[1:]):
        a.end = min(a.end, b.start)


def _is_cut(between: List[_Unit], gap: float) -> bool:
    return (gap >= PAUSE_CUT_S or any(unit.kind == END_MARK for unit in between)
            or gap >= WEAK_MARK_PAUSE_S and any(unit.kind == WEAK_MARK for unit in between))


def _pieces(units: List[_Unit]) -> List[List[_Unit]]:
    """The units split at the cuts. Marks before a cut close the piece before it; opening marks go with the piece
    after it."""
    spoken = [i for i, unit in enumerate(units) if unit.kind == SPOKEN]
    if not spoken:
        return []
    pieces: List[List[_Unit]] = []
    current = list(units[:spoken[0] + 1])
    for i, j in zip(spoken, spoken[1:]):
        between = units[i + 1:j]
        if _is_cut(between, units[j].start - units[i].end):
            pieces.append(current + [unit for unit in between if unit.kind != OPEN_MARK])
            current = [unit for unit in between if unit.kind == OPEN_MARK] + [units[j]]
        else:
            current.extend(between + [units[j]])
    pieces.append(current + list(units[spoken[-1] + 1:]))
    return pieces


def cut(tokens: Sequence, duration: float) -> List[Subtitle]:
    """The subtitles of a film ``duration`` seconds long."""
    units = _units(tokens)
    _clean_times(units, duration)
    pieces = _pieces(units)
    while pieces and pieces[0] and pieces[0][0].kind in (END_MARK, WEAK_MARK, SPACE):
        pieces[0].pop(0)  # a closing mark before the first word closes nothing
    subtitles: List[Subtitle] = []
    previous_end = 0.0
    for piece in pieces:
        text = "".join(unit.text for unit in piece).strip()
        spoken = [unit for unit in piece if unit.kind == SPOKEN]
        if not text or not spoken:
            continue
        start, end = spoken[0].start, spoken[-1].end
        if end <= start:
            end = min(start + MIN_DISPLAY_S, duration)
            if end <= start:
                start = max(end - MIN_DISPLAY_S, previous_end)
        subtitles.append((text, start, end))
        previous_end = end
    for i, (text, start, end) in enumerate(subtitles[:-1]):  # the repair above must not reach into the next one
        if end > subtitles[i + 1][1]:
            subtitles[i] = (text, start, max(start, subtitles[i + 1][1]))
    return _keep_without_length(subtitles)


def _keep_without_length(subtitles: List[Subtitle]) -> List[Subtitle]:
    """A subtitle without length (the next starts at the same time) becomes the first line of the next one, and the
    film's last becomes the last line of the one before: an SRT file cannot show it by itself."""
    out: List[Subtitle] = []
    pending: List[Tuple[str, float]] = []
    for text, start, end in subtitles:
        if end <= start:
            pending.append((text, start))
            continue
        if pending:
            text = "\n".join([t for t, _ in pending] + [text])
            start = min([s for _, s in pending] + [start])
            pending = []
        out.append((text, start, end))
    if pending:
        if out:
            text, start, end = out[-1]
            out[-1] = ("\n".join([text] + [t for t, _ in pending]), start, end)
        else:
            start = min(s for _, s in pending)
            out.append(("\n".join(t for t, _ in pending), start, start + MIN_DISPLAY_S))
    return out
