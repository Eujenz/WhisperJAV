"""Japanese lines to Simplified Chinese ones with Sakura-14B, about ten at a time, after the ten before them.

The model sees a scene, not single lines: Japanese leaves out who does what. ``chat`` is a TranslationServer, or
anything that takes messages and gives text.
"""

from typing import Callable, Dict, List, Optional, Sequence

from whisperjav.lite.subtitles import Line
from whisperjav.quality_zh.wording import GLOSSARY, KANA, readings

CHUNK_LINES = 10
NEW_CHUNK_S = 45  # a pause this long ends a chunk
NEW_SCENE_S = 90  # and this long, what was said before is forgotten
# The model card's own prompt, word for word
PROMPT = f"根据以下术语表（可以为空）：\n{GLOSSARY}\n将下面的日文文本根据对应关系和备注翻译成中文："
Chat = Callable[[List[Dict[str, str]]], str]


def chunks(lines: Sequence[Line]) -> List[List[Line]]:
    out: List[List[Line]] = []
    for line in lines:
        if out and line.start - out[-1][-1].end < NEW_CHUNK_S and len(out[-1]) < CHUNK_LINES:
            out[-1].append(line)
        else:
            out.append([line])
    return out


def _ask(chat: Chat, before: Optional[tuple], text: str) -> str:
    history = [{"role": "user", "content": before[0]}, {"role": "assistant", "content": before[1]}] if before else []
    return chat(history + [{"role": "user", "content": PROMPT + text}])


def _wrong(answer: str, source: str) -> bool:
    """Left in Japanese, or the model ran away."""
    return bool(KANA.search(answer)) or len(answer) > 3 * len(source) + 8


def translate(lines: Sequence[Line], chat: Chat, progress: Optional[Callable[[float], None]] = None) -> List[str]:
    """One Chinese text for each line; empty where the model gave none that can be used."""
    out: List[str] = []
    before, last_end, parts = None, 0.0, chunks(lines)
    for i, part in enumerate(parts, 1):
        if part[0].start - last_end > NEW_SCENE_S:
            before = None
        source = [readings(line.text) for line in part]
        answers = [a.strip() for a in _ask(chat, before, "\n".join(source)).split("\n") if a.strip()]
        if len(answers) != len(source):  # which line belongs to which is lost: one at a time
            answers = [_ask(chat, before, text).replace("\n", " ") for text in source]
        for k, (answer, text) in enumerate(zip(answers, source)):
            if _wrong(answer, text):
                again = _ask(chat, None, text).replace("\n", " ")
                answers[k] = "" if _wrong(again, text) else again
        before, last_end = ("\n".join(source), "\n".join(a or "…" for a in answers)), part[-1].end
        out += answers
        if progress:
            progress(i / len(parts))
    return out


def on_screen(lines: Sequence[Line], texts: Sequence[str]) -> List[Line]:
    """The Chinese subtitles: up long enough to be read, never two at once, the same text twice in a row as one."""
    shown = [(line, text) for line, text in zip(lines, texts) if text.strip()]
    out: List[Line] = []
    for i, (line, text) in enumerate(shown):
        room = shown[i + 1][0].start - 0.04 if i + 1 < len(shown) else float("inf")
        end = min(max(line.end, line.start + max(1.0, 0.16 * len(text))), room, line.start + 8)
        end = max(end, line.start + 0.3)
        if out and text == out[-1].text and line.start - out[-1].end < 1 and len(text) > 1:
            out[-1] = Line(out[-1].start, end, text)
        else:
            out.append(Line(line.start, end, text))
    return out
