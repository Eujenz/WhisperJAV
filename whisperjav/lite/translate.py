"""Japanese subtitle texts to English and Chinese on the CPU, without a server or an account.

Mozilla trains one small model for each pair with English, so Chinese is reached through English: the English
subtitles are a by-product, and both languages together take two models of 44 MB.
"""

import re
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from typing import Callable, Dict, Iterable, List, Optional, Sequence

from whisperjav.lite.marian import MarianTranslator
from whisperjav.lite.models import translation_files
from whisperjav.lite.phrases import plain_wording, stock_line

ENGLISH, TRADITIONAL, SIMPLIFIED = "en", "zh-hant", "zh-hans"
LANGUAGES = (ENGLISH, TRADITIONAL, SIMPLIFIED)

_SENTENCE_END = re.compile(r"(?<=[。？！?!])(?=[^。？！?!」』）)\s])")
_CJK = "\u3400-\u9fff\u3000-\u303f\uff00-\uffef"
_JAPANESE = re.compile(r"[\u3040-\u30fa\u30fc-\u30ff\u3400-\u9fff]")
_STUCK = re.compile(r"([^\d]{1,20}?)\1{3,}")
_WIDE = str.maketrans(",?!:;", "，？！：；")


def wide_punctuation(text: str) -> str:
    """Full-width marks beside Chinese characters, as Chinese is written; numbers and Latin text are left alone."""
    text = re.sub(rf"(?<=[{_CJK}])\s*[,?!:;]+|[,?!:;]+(?=[{_CJK}])", lambda m: m.group().strip().translate(_WIDE), text)
    text = re.sub(rf"(?<=[{_CJK}])\.(?=\s*(?:$|[{_CJK}]))", "。", text)
    return re.sub(rf"(?<=[，？！：；。])\s+(?=[{_CJK}])", "", text)


def tidy_english(text: str) -> str:
    """What the small model gets wrong around a sentence: a fragment it only copied is dropped, more than three
    repeats in a row become three, and a sentence starts with a capital."""
    if _JAPANESE.search(text):
        return ""
    text = re.sub(r"\bi\b(?=$|[\s'’])", "I", _STUCK.sub(r"\1\1\1", text))
    return text[:1].upper() + text[1:]


def tidy_chinese(text: str) -> str:
    return wide_punctuation(_STUCK.sub(r"\1\1\1", text))


class SubtitleTranslator:
    """Loads its models in the background from the start for the given ``languages``, others when first used."""

    def __init__(self, languages: Sequence[str] = (), log: Optional[Callable[[str], None]] = None,
                 loader: Optional[Executor] = None):
        self._log = log
        self._models: Dict[str, Future] = {}
        self._loader = loader or ThreadPoolExecutor(2)
        for pair in ["ja-en"] * bool(languages) + [f"en-{x}" for x in languages if x != ENGLISH]:
            self._load(pair)

    def _load(self, pair: str) -> Future:
        if pair not in self._models:
            self._models[pair] = self._loader.submit(lambda: MarianTranslator(translation_files(pair, self._log)))
        return self._models[pair]

    def _model(self, pair: str) -> MarianTranslator:
        return self._load(pair).result()

    def __call__(self, texts: Sequence[str], languages: Sequence[str]) -> Dict[str, List[str]]:
        """The Japanese ``texts`` in each of ``languages``, in the same order."""
        # The models were trained on single sentences: a subtitle with several is translated sentence by sentence.
        rows = [[s for s in _SENTENCE_END.split(" ".join(text.split())) if s] for text in texts]
        stock = {sentence: stock_line(sentence) for row in rows for sentence in row}
        unknown = [sentence for sentence, known in stock.items() if not known]
        english = dict(zip(unknown, self._each("ja-en", map(plain_wording, unknown), tidy_english)))
        out = {ENGLISH: [" ".join(filter(None, (stock[s][ENGLISH] if stock[s] else english[s] for s in row)))
                         for row in rows]}
        for language in languages:
            if language != ENGLISH:
                done = dict(zip(unknown, self._each(f"en-{language}", english.values(), tidy_chinese)))
                out[language] = ["".join(stock[s][language] if stock[s] else done[s] for s in row) for row in rows]
        return {language: out[language] for language in languages}

    def _each(self, pair: str, sentences: Iterable[str], tidy: Callable[[str], str]) -> List[str]:
        return [tidy(text) for text in self._model(pair)(list(sentences))]


def translate_file(input_path, output_path, source: str, target: str, script: str = "traditional",
                   log: Optional[Callable[[str], None]] = None):
    """One .srt file into ``target`` ("english" or "chinese"), for WhisperJAV's translation service (provider
    ``lite``). ``script``: "simplified" for Simplified Chinese; anything else is Traditional."""
    from whisperjav.lite.subtitles import read_srt, with_texts, write_srt

    if source != "japanese" or target not in ("english", "chinese"):
        raise ValueError(f"The lite translator turns Japanese into English or Chinese, not {source} into {target}. "
                         "Choose another provider.")
    language = ENGLISH if target == "english" else SIMPLIFIED if script == "simplified" else TRADITIONAL
    lines = read_srt(input_path)
    texts = SubtitleTranslator([language], log)([line.text for line in lines], [language])[language]
    return write_srt(output_path, with_texts(lines, texts))
