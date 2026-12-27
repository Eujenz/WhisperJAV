"""``python -m whisperjav.lite film.mp4``: Japanese, English and Traditional Chinese subtitles of a film.

An .srt file as input is only translated. ``python -m whisperjav --mode lite`` (app.py) takes folders too.
"""

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from whisperjav.lite.models import DEFAULT_SPEECH_MODEL, SPEECH_MODELS, LiteModelError, speech_files
from whisperjav.lite.subtitles import Line, read_srt, spoken_only, to_lines, with_texts, write_srt
from whisperjav.log import logger

JAPANESE = "ja"
# What a user may type -> the language's own code, which is also the ending of its file.
LANGUAGE_CODES = {"ja": "ja", "japanese": "ja", "en": "en", "english": "en", "zh": "zh-hant", "chinese": "zh-hant",
                  "zh-tw": "zh-hant", "zh-hant": "zh-hant", "zh-cn": "zh-hans", "zh-hans": "zh-hans"}
DEFAULT_LANGUAGES = "ja,en,zh-hant"
Log = Callable[[str], None]


def parse_languages(text: str) -> List[str]:
    codes = []
    for word in text.replace(" ", "").lower().split(","):
        if word not in LANGUAGE_CODES:
            raise argparse.ArgumentTypeError(f"unknown language '{word}' (choose from: ja, en, zh-hant, zh-hans)")
        if LANGUAGE_CODES[word] not in codes:
            codes.append(LANGUAGE_CODES[word])
    return codes


def read_audio(path: Path) -> np.ndarray:
    """The first sound track as 16 kHz mono int16; holes in it are filled with silence, so that no later subtitle comes
    early."""
    command = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-vn", "-af", "aresample=async=1", "-ac", "1",
               "-ar", "16000", "-f", "s16le", "-"]
    try:
        done = subprocess.run(command, capture_output=True)
    except FileNotFoundError:
        raise RuntimeError("FFmpeg not found. Please install FFmpeg.") from None
    if done.returncode or not done.stdout:
        raise RuntimeError(f"FFmpeg could not read {path}: {done.stderr.decode('utf-8', 'replace').strip()}")
    if done.stderr.strip():
        problems = done.stderr.decode("utf-8", "replace").strip().splitlines()
        logger.warning(f"Part of the audio of {path.name} may be damaged: {len(problems)} messages from FFmpeg, "
                       f"the first: {problems[0]}")
    return np.frombuffer(done.stdout, np.int16)


class LiteTranscriber:
    """Speech recognition and translation. Everything the ``languages`` need is loaded in the background from the start,
    so that it is ready when the sound has been read."""

    def __init__(self, languages: Sequence[str], model: str = DEFAULT_SPEECH_MODEL, log: Optional[Log] = None,
                 speech: bool = True):
        from whisperjav.lite.translate import SubtitleTranslator

        self.languages = list(languages)
        self._targets = [language for language in self.languages if language != JAPANESE]
        self._model, self._log = model, log
        loader = ThreadPoolExecutor(1)  # the speech model first; the others are ready before they are needed
        self._speech = loader.submit(self._load_speech) if speech else None
        self._translator = SubtitleTranslator(self._targets, log, loader)

    def _load_speech(self):
        from whisperjav.lite.speech import SpeechRecogniser

        return SpeechRecogniser(*speech_files(self._model, self._log), SPEECH_MODELS[self._model].max_chunk_s)

    def transcribe(self, audio: np.ndarray, progress: Optional[Callable[[float], None]] = None) -> List[Line]:
        lines = to_lines(self._speech.result()(audio, progress), len(audio) / 16000)
        spoken = spoken_only(lines)
        if self._log and len(spoken) < len(lines):
            self._log(f"Left out {len(lines) - len(spoken)} of {len(lines)} lines: only moans or breathing")
        return spoken

    def translate(self, lines: Sequence[Line]) -> Dict[str, List[Line]]:
        """The Japanese ``lines`` in each of the languages, Japanese itself included when it is one of them."""
        texts = self._translator([line.text for line in lines], self._targets) if self._targets else {}
        return {language: with_texts(lines, texts[language]) if language in texts else list(lines)
                for language in self.languages}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="whisperjav-lite",
        description="Japanese, English and Chinese subtitles from small models, on an ordinary CPU.")
    parser.add_argument("input", nargs="+", type=Path, help="video or audio files, or .srt files to translate")
    parser.add_argument("--to", type=parse_languages, default=parse_languages(DEFAULT_LANGUAGES), metavar="LANGUAGES",
                        help=f"comma-separated: ja, en, zh-hant, zh-hans (default: {DEFAULT_LANGUAGES})")
    parser.add_argument("--model", choices=sorted(SPEECH_MODELS), default=DEFAULT_SPEECH_MODEL,
                        help="speech model (default: %(default)s)")
    parser.add_argument("--output-dir", type=Path, help="where to write (default: beside each input)")
    args = parser.parse_args(argv)

    def log(text: str) -> None:
        print(text, file=sys.stderr, flush=True)

    subtitles_only = all(path.suffix.lower() == ".srt" for path in args.input)
    work, failed = LiteTranscriber(args.to, args.model, log, speech=not subtitles_only), 0
    for path in args.input:
        started = time.perf_counter()
        try:
            folder = args.output_dir or path.parent
            folder.mkdir(parents=True, exist_ok=True)
            is_srt = path.suffix.lower() == ".srt"
            if is_srt:
                lines, seconds = read_srt(path), 0.0
            else:
                audio = read_audio(path)
                lines, seconds = work.transcribe(audio), len(audio) / 16000
            for language, subtitles in work.translate(lines).items():
                target = folder / f"{path.stem.removesuffix('.ja') if is_srt else path.stem}.{language}.srt"
                if not (is_srt and language == JAPANESE):
                    log(str(write_srt(target, subtitles)))
            took = time.perf_counter() - started
            log(f"{path.name}: {len(lines)} lines in {took:.1f} s"
                + (f", {seconds / took:.0f} times faster than playing it" if seconds else ""))
        except (OSError, RuntimeError, ValueError) as e:
            failed += 1
            log(f"{path}: {e}")
            if isinstance(e, LiteModelError):
                break
    return 1 if failed else 0
