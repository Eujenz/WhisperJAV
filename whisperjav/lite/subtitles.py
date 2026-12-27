"""Timed tokens to subtitle lines, and SRT files."""

import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import List, Sequence

from whisperjav.lite.cutting import cut
from whisperjav.lite.sounds import is_sound_only
from whisperjav.lite.speech import Token

TAIL_S = 0.2  # a CTC model marks where a word is, not how long it lasts: its last syllable sounds on
SHORTEST_S = 0.5  # Netflix's Japanese Timed Text Style Guide, I.9


@dataclass(frozen=True)
class Line:
    start: float
    end: float
    text: str


def to_lines(tokens: Sequence[Token], duration: float) -> List[Line]:
    """The film's tokens as subtitle lines, cut at a sentence-end mark or a pause (cutting.py). The cuts made for
    the model (speech.cut_points) are no line breaks by themselves."""
    if not tokens:
        return []
    pieces = cut(tokens, duration)
    lines, previous_end = [], 0.0
    for i, (text, start, end) in enumerate(pieces):
        room = pieces[i + 1][1] if i + 1 < len(pieces) else duration
        start = max(previous_end, start)
        end = max(end, min(max(end + TAIL_S, start + SHORTEST_S), room))
        lines.append(Line(start, end, re.sub(r"([。、])\1+", r"\1", text)))
        previous_end = end
    return lines


def spoken_only(lines: Sequence[Line]) -> List[Line]:
    return [line for line in lines if not is_sound_only(line.text)]


def _stamp(seconds: float) -> str:
    ms = round(seconds * 1000)
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


def write_srt(path: Path, lines: Sequence[Line]) -> Path:
    blocks = [f"{i}\n{_stamp(line.start)} --> {_stamp(line.end)}\n{line.text}\n" for i, line in enumerate(lines, 1)]
    Path(path).write_text("\n".join(blocks), encoding="utf-8")
    return Path(path)


def read_srt(path: Path) -> List[Line]:
    import srt

    return [Line(s.start.total_seconds(), s.end.total_seconds(), s.content)
            for s in srt.parse(Path(path).read_text(encoding="utf-8-sig"))]


def with_texts(lines: Sequence[Line], texts: Sequence[str]) -> List[Line]:
    """The same times with other texts; a line whose text is empty is left out."""
    return [replace(line, text=text) for line, text in zip(lines, texts) if text]
