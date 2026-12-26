"""The rules around the translation model: its glossary, readings it gets wrong, and Chinese characters.

The model reads 行く as "to go". In this material it nearly always means orgasm, and in kana (イク) the glossary's
entry catches it. The rules are narrow on purpose: 家に行く, 一緒に行こう and the like stay as they are.
"""

import re
from pathlib import Path
from typing import Dict, List, Sequence

from whisperjav.lite.subtitles import Line
from whisperjav.quality_zh.fuse import is_speech, tidy

GLOSSARY = "イく->高潮 #性爱场景\n責める->欺负\nカメラ->镜头\n奥->深处"
KANA = re.compile("[ぁ-んァ-ヺ]")

_ME_TOO = re.compile("俺もそろそろイカ|俺もイカ|俺も行か")
_LET_ME = re.compile("イカ(?:さ)?せてもらう(?:から)?")
_HERE_I_GO = re.compile("行くぞ|いくぞ")
_KANJI = re.compile(r"(?<![にへをてで奥上下前])(?<!まで)行(?=[くきかけっこ])")
_HIRAGANA = re.compile(r"いく(?=$|[なぞ。、!])|いき(?=たい)|いけ(?=な[かい])")


def readings(text: str) -> str:
    text = _ME_TOO.sub(lambda m: m[0].replace("行か", "イカ"), text)
    text = _LET_ME.sub("射精するから", text)
    if _HERE_I_GO.search(text):  # said before he starts, not at the end
        return _HERE_I_GO.sub("始めるぞ" if len(text) < 6 else "入れるぞ", text)
    text = _KANJI.sub("イ", text)
    return _HIRAGANA.sub(lambda m: "イ" + m[0][1:], text)


def worth_translating(lines: Sequence[Line]) -> List[Line]:
    """Without moans; a word said three times and more is kept twice."""
    lines = [Line(line.start, line.end, tidy(line.text)) for line in lines]
    return [Line(line.start, line.end, re.sub(r"(.{2,8}?)\1{2,}", r"\1\1", line.text))
            for line in lines if is_speech(line.text)]


class TraditionalChinese:
    """Simplified to Traditional Chinese as written in Taiwan: OpenCC's "s2tw", from OpenCC's own tables.

    The longest entry that fits is replaced, phrases (后天 -> 後天) and characters together; then Taiwan's variants."""

    def __init__(self, tables: Dict[str, Path]):
        def read(name: str) -> Dict[str, str]:
            rows = (row.split("\t") for row in tables[name].read_text(encoding="utf-8").splitlines() if "\t" in row)
            return {key: values.split(" ")[0] for key, values in rows}

        self._first = {**read("STCharacters"), **read("STPhrases")}
        self._second = read("TWVariants")

    @staticmethod
    def _replace(text: str, table: Dict[str, str], longest: int) -> str:
        out, at = [], 0
        while at < len(text):
            for length in range(min(longest, len(text) - at), 0, -1):
                found = table.get(text[at:at + length])
                if found is not None:
                    break
            else:
                length, found = 1, text[at]
            out.append(found)
            at += length
        return "".join(out)

    def __call__(self, text: str) -> str:
        text = self._replace(text, self._first, max(map(len, self._first)))
        text = self._replace(text, self._second, 1)
        return text.replace("臺", "台").replace("撅", "翹").replace("不準", "不准")


def subtitle_marks(text: str) -> str:
    """Full-width marks and corner quotes; no full stop at the end of a subtitle."""
    return text.translate(str.maketrans("?!,“”", "？！，「」")).removesuffix("。")
