"""Three transcripts of one film to one.

Whisper large-v2 is the base: its lines read best. Qwen3-ASR hears lines that it misses, and hears some better. Lite's
small model is the judge: it is weaker than both, but a CTC model does not make sentences up, so a line of Qwen's is
taken only where the small model heard something like it.
"""

import difflib
import re
from typing import List, Sequence

from whisperjav.lite.subtitles import Line

_MOAN = re.compile(r"^[あいうえおんはひふへほっぁぃぅぇぉゃゅょーくちゅつ…。、!?！？~\s]+$")
_REAL = ("はい", "いく", "いい")  # words, although made of those letters
# What Whisper and its relatives write over silence and music
_INVENTED = re.compile(r"おやすみなさい|ご視聴|字幕|チャンネル登録|^[(（].*[)）]$|^[「『]")
# Who speaks, as television subtitles write it. Whisper guesses it: (娘)うん, 娘「うん」, 父)うん, 娘:うん
_IN_BRACKETS = re.compile(r"[(（\[【][^()（）\[\]【】]{1,12}[)）\]】]")
_BEFORE_A_MARK = re.compile(r"(?:^|(?<=[\s。、！？!?…~〜]))[^\s\d:：()（）「」。、！？!?…~〜]{1,6}[:：)）]")
_BEFORE_A_QUOTE = re.compile(
    r"^(?:お?(?:母|父|兄|姉|じい|ばあ|爺|婆)(?:さん|ちゃん)?|ママ|パパ|娘|息子|弟|妹|おじさん|おばさん|犬|猫|男性?|女性?|スタッフ)"
    r"\s*(?=[「『])")
_QUOTED = re.compile(r"^[「『]([^「」『』]*)[」』]?$")


def _bare(text: str) -> str:
    return re.sub(r"[^\w]|[ーっ]", "", text)


def tidy(text: str) -> str:
    return re.sub(r"^[…、。\s]+|…+$", "", text).strip()


def without_labels(text: str) -> str:
    """Without the names of speakers and sounds: they are guesses, and the translation model believes them."""
    bare = _BEFORE_A_QUOTE.sub("", _BEFORE_A_MARK.sub(" ", _IN_BRACKETS.sub(" ", text)).strip())
    if bare == text.strip():
        return text
    return re.sub(r"\s+", " ", _QUOTED.sub(r"\1", bare)).strip()


def is_speech(text: str) -> bool:
    bare = _bare(text)
    return len(bare) >= 2 and (not _MOAN.match(text) or bare in _REAL)


def likeness(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, _bare(a), _bare(b), autojunk=False).ratio()


def _overlap(a: Line, start: float, end: float) -> float:
    return min(a.end, end) - max(a.start, start)


def _usable(lines: Sequence[Line]) -> List[Line]:
    lines = [Line(line.start, line.end, tidy(without_labels(line.text))) for line in lines]
    return [line for line in lines if is_speech(line.text) and not _INVENTED.search(line.text)]


def fuse(base: Sequence[Line], helper: Sequence[Line], small: Sequence[Line]) -> List[Line]:
    tidied = [Line(line.start, line.end, tidy(without_labels(line.text))) for line in base]
    groups: List[list] = []  # [start, end, [(line, is it from the helper)]]: lines that share their time
    everything = [(x, False) for x in _usable(base)] + [(x, True) for x in _usable(helper)]
    for line, helps in sorted(everything, key=lambda x: (x[0].start, x[0].end)):
        if groups and line.start < groups[-1][1] - 0.25:
            groups[-1][1] = max(groups[-1][1], line.end)
            groups[-1][2].append((line, helps))
        else:
            groups.append([line.start, line.end, [(line, helps)]])

    chosen = []
    for start, end, members in groups:
        ours, theirs = [x for x, helps in members if not helps], [x for x, helps in members if helps]
        if not ours:
            chosen += [(x, True) for x in theirs if _supported(x, small) and not _repeats(x, tidied)]
            continue
        better = False
        if theirs:
            judge = "".join(s.text for s in small if _overlap(s, start, end) > 0.5 * (s.end - s.start))
            a, b = "".join(x.text for x in ours), "".join(x.text for x in theirs)
            like_a, like_b = likeness(a, judge), likeness(b, judge)
            better = bool(_bare(judge)) and like_b >= 0.5 and like_b > like_a + 0.12 \
                and 0.5 < len(_bare(b)) / len(_bare(a)) < 2
        chosen += [(x, better) for x in (theirs if better else ours)]
    return _in_order(chosen)


def _supported(line: Line, small: Sequence[Line]) -> bool:
    near = "".join(s.text for s in small if _overlap(s, line.start - 1, line.end + 1) > 0)
    return likeness(near, line.text) >= 0.35


def _repeats(line: Line, base: Sequence[Line]) -> bool:
    """The base has this sentence close by: the two models only disagree about when it is said."""
    return len(_bare(line.text)) >= 6 and any(
        abs(x.start - line.start) < 30 and likeness(x.text, line.text) > 0.6 for x in base)


def _in_order(chosen) -> List[Line]:
    out: List[tuple] = []
    for line, helps in sorted(chosen, key=lambda x: (x[0].start, x[0].end)):
        if out:
            before, before_helps = out[-1]
            if line.start < before.end:
                before = Line(before.start, max(before.start + 0.3, line.start - 0.02), before.text)
                out[-1] = (before, before_helps)
            if line.start - before.start < 6 and helps != before_helps and _bare(line.text) == _bare(before.text):
                continue
        out.append((line, helps))
    return [line for line, _helps in out]
