"""Timed tokens to subtitle lines, and SRT files."""

import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import List, Sequence

from whisperjav.crispasr.engine import CrispSegment, CrispToken
from whisperjav.crispasr.lines import tokens_rule
from whisperjav.lite.speech import Token

TAIL_S = 0.2  # a CTC model marks where a word is, not how long it lasts: its last syllable sounds on
SHORTEST_S = 0.5  # Netflix's Japanese Timed Text Style Guide, I.9


@dataclass(frozen=True)
class Line:
    start: float
    end: float
    text: str


def to_lines(tokens: Sequence[Token], duration: float) -> List[Line]:
    """The film's tokens as subtitle lines, cut where WhisperJAV's CrispASR pipelines cut: at a sentence-end mark or a
    pause. The cuts made for the model (speech.cut_points) are no line breaks by themselves."""
    if not tokens:
        return []
    segment = CrispSegment("".join(t.text for t in tokens), 0.0, duration,
                           tokens=tuple(CrispToken(t.text, t.start, t.end, None) for t in tokens))
    cut = tokens_rule(0.0, duration, [segment])
    lines, previous_end = [], 0.0
    for i, (text, start, end) in enumerate(cut):
        room = cut[i + 1][1] if i + 1 < len(cut) else duration
        start = max(previous_end, start)
        end = max(end, min(max(end + TAIL_S, start + SHORTEST_S), room))
        lines.append(Line(start, end, re.sub(r"([。、])\1+", r"\1", text)))
        previous_end = end
    return lines


def _sound_rule():
    """WhisperJAV's rule for lines of moans and breathing, as every other mode drops them.

    Its file is loaded by path: importing it the usual way runs its package first, which loads torch (seven seconds)."""
    import importlib.util

    import whisperjav

    path = (Path(whisperjav.__file__).parent / "modules" / "subtitle_pipeline" / "cleaners"
            / "nonlinguistic_utterance_filter.py")
    spec = importlib.util.spec_from_file_location("whisperjav.lite._nonlinguistic_utterance_filter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.NonlinguisticUtteranceFilter.is_nonlinguistic


def spoken_only(lines: Sequence[Line]) -> List[Line]:
    is_sound = _sound_rule()
    return [line for line in lines if not is_sound(line.text)]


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
