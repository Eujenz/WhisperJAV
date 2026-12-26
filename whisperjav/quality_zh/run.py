"""One film's audio to Chinese subtitles, and the Japanese transcript they come from."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Sequence

import numpy as np

from whisperjav.lite.subtitles import Line
from whisperjav.quality_zh import models, speech
from whisperjav.quality_zh.fuse import fuse
from whisperjav.quality_zh.server import TranslationServer
from whisperjav.quality_zh.translate import on_screen, translate
from whisperjav.quality_zh.wording import TraditionalChinese, subtitle_marks, worth_translating

LANGUAGES = ("zh-hant", "zh-hans", "ja")
DEFAULT_LANGUAGES = "zh-hant,ja"
Log = Callable[[str], None]


def parse_languages(text: str) -> List[str]:
    codes = list(dict.fromkeys(text.replace(" ", "").lower().split(",")))
    for code in codes:
        if code not in LANGUAGES:
            raise argparse.ArgumentTypeError(f"unknown language '{code}' (choose from: {', '.join(LANGUAGES)})")
    return codes


class QualityTranscriber:
    def __init__(self, languages: Sequence[str], temp_dir: Path, log: Log, device=None):
        self.languages, self._temp, self._log, self._device = list(languages), Path(temp_dir), log, device
        self._files = None

    def prepare(self) -> None:
        """Stops here, before any audio is read, when this PC cannot do it; downloads on first use."""
        if self._files is None:
            models.check_gpu(self._device)
            self._files = models.prepare(self._temp, self._log, self.languages)

    def _progress(self, what: str) -> Callable[[float], None]:
        """A line for each fifth of the work."""
        said = 0

        def progress(share: float) -> None:
            nonlocal said
            if int(share * 5) > said:
                said = int(share * 5)
                self._log(f"{what}: {said * 20}%")

        return progress

    def transcribe(self, audio: np.ndarray) -> List[Line]:
        from whisperjav.lite.run import LiteTranscriber

        self.prepare()
        mark = time.time()
        with ThreadPoolExecutor(1) as pool:  # Lite's model on the processor while Whisper has the GPU
            small_job = pool.submit(lambda: LiteTranscriber(["ja"], "small", self._log).transcribe(audio))
            with speech.WhisperListener(self._files.whisper) as whisper:
                base = whisper.listen(audio, speech.speech_spans(audio), self._progress("Whisper large-v2"))
                small = small_job.result()
                again = whisper.listen_again(audio, speech.unheard_spans(base, small))
        base = sorted(base + again, key=lambda line: (line.start, line.end))
        self._log(f"Whisper large-v2: {len(base)} lines, small model: {len(small)}, {time.time() - mark:.0f} s")
        mark = time.time()
        helper = speech.listen_with_qwen(self._files.qwen, audio, speech.sentence_spans(small),
                                         self._progress("Qwen3-ASR"))
        lines = worth_translating(fuse(base, helper, small))
        self._log(f"Qwen3-ASR: {len(helper)} lines, {time.time() - mark:.0f} s; {len(lines)} lines of the three kept")
        return lines

    def translate(self, lines: Sequence[Line]) -> Dict[str, List[Line]]:
        out: Dict[str, List[Line]] = {}
        chinese = [code for code in self.languages if code != "ja"]
        if chinese:
            texts: List[str] = []
            if lines:
                with TranslationServer(self._files.server, self._files.sakura, self._temp / "llama-server.log") as chat:
                    texts = translate(lines, chat, self._progress("Translation"))
            empty = sum(not text for text in texts)
            if empty:
                self._log(f"{empty} of {len(lines)} lines could not be translated and are left out")
            for code in chinese:
                convert = TraditionalChinese(self._files.tables) if code == "zh-hant" else str
                out[code] = on_screen(lines, [subtitle_marks(convert(text)) for text in texts])
        if "ja" in self.languages:
            out["ja"] = list(lines)
        return {code: out[code] for code in self.languages}
