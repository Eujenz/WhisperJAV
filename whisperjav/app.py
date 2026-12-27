"""``python -m whisperjav film.mp4``: the subtitles of films and folders of films. The window (webview_gui) runs this.

Beside a film, or in the chosen folder, it writes the subtitle files and nothing else. The log of the last run is
~/.cache/whisperjav/run/last-run.log.
"""

import argparse
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from whisperjav.crispasr.errors import CrispASRSetupError
from whisperjav.lite.models import DEFAULT_SPEECH_MODEL, SPEECH_MODELS, LiteModelError
from whisperjav.log import cache_root, logger

QUALITY, LITE = "quality-zh", "lite"
LANGUAGES = {QUALITY: ("zh-hant", "zh-hans", "ja"), LITE: ("zh-hant", "zh-hans", "ja", "en")}
DEFAULT_LANGUAGES = "zh-hant,ja"
MEDIA = frozenset({".mp4", ".avi", ".mkv", ".mov", ".wmv", ".flv", ".webm", ".m4v", ".mpg", ".mpeg", ".ts", ".m2ts",
                   ".vob", ".mp3", ".wav", ".flac", ".aac", ".ogg", ".wma", ".m4a", ".m4b", ".opus"})
EVENT = "@@"  # starts a line of --events
Report = Callable[[Dict], None]


@dataclass(frozen=True)
class Film:
    path: Path
    root: Optional[Path] = None  # the folder it was found in

    def folder(self, output_dir: Optional[Path]) -> Path:
        """Beside the film, or in the chosen folder, which keeps the subfolders of a folder of films."""
        if output_dir is None:
            return self.path.parent
        return output_dir / self.path.parent.relative_to(self.root) if self.root else output_dir

    def subtitles(self, languages: Sequence[str], output_dir: Optional[Path]) -> Dict[str, Path]:
        folder = self.folder(output_dir)
        return {code: folder / f"{self.path.stem}.{code}.whisperjav.srt" for code in languages}


def find_films(inputs: Sequence[str]) -> List[Film]:
    """The media files among ``inputs``; a folder stands for every media file below it."""
    films, seen = [], set()
    for text in inputs:
        path = Path(os.path.abspath(text))
        if path.is_dir():
            found = [Film(p, path) for p in sorted(path.rglob("*")) if p.suffix.lower() in MEDIA and p.is_file()]
        else:
            found = [Film(path)] if path.suffix.lower() in MEDIA and path.is_file() else []
        for film in found:
            key = os.path.normcase(film.path)
            if key not in seen:
                seen.add(key)
                films.append(film)
    return films


def films_from_stdin() -> List[Film]:
    """The window's list, [[film, its folder or null], ...]: too long for a command line when there are many."""
    return [Film(Path(path), Path(root) if root else None) for path, root in json.load(sys.stdin)]


def make_transcriber(mode: str, languages: Sequence[str], lite_model: str):
    if mode == QUALITY:
        from whisperjav.quality_zh.run import QualityTranscriber

        work = QualityTranscriber(languages, cache_root() / "run", logger.info)
        work.prepare()  # stops here when this PC cannot do it
        return work
    from whisperjav.lite.run import LiteTranscriber

    return LiteTranscriber(languages, lite_model, logger.info)


def do_film(film: Film, targets: Dict[str, Path], work) -> int:
    """Writes the subtitle files; the number of lines of the first."""
    from whisperjav.lite.run import read_audio
    from whisperjav.lite.subtitles import write_srt

    logger.info(f"Reading the audio of {film.path.name}")
    subtitles = work.translate(work.transcribe(read_audio(film.path)))
    for code, path in targets.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        write_srt(path, subtitles[code])
        logger.info(f"Written: {path}")
    return len(subtitles[next(iter(targets))])


def run(films: Sequence[Film], mode: str, languages: Sequence[str], output_dir: Optional[Path] = None,
        overwrite: bool = False, lite_model: str = DEFAULT_SPEECH_MODEL, report: Report = lambda event: None) -> int:
    """0: every film has its subtitles; 1: some failed; 2: nothing can be done on this PC."""
    work, failed = None, 0
    written: Set[Tuple[str, str]] = set()
    for index, film in enumerate(films):
        targets = film.subtitles(languages, output_dir)

        def tell(state: str, index=index, film=film, **more) -> None:
            report({"event": "film", "index": index, "path": str(film.path), "state": state, **more})

        started = time.monotonic()
        logger.info(f"[{index + 1}/{len(films)}] {film.path}")
        try:
            key = (os.path.normcase(film.folder(output_dir)), film.path.stem.lower())
            if key in written:
                raise ValueError("another film of the same name writes the same subtitle files")
            wanted = {code: path for code, path in targets.items() if overwrite or not path.exists()}
            if not wanted:
                logger.info("Skipped: it has its subtitles already")
                tell("skipped", files=[str(path) for path in targets.values()])
                written.add(key)
                continue
            tell("working")
            work = work or make_transcriber(mode, languages, lite_model)
            lines = do_film(film, wanted, work)
            written.add(key)
            seconds = time.monotonic() - started
            logger.info(f"Done: {lines} lines in {seconds:.0f} s")
            tell("done", lines=lines, seconds=round(seconds), files=[str(path) for path in targets.values()])
        except (CrispASRSetupError, LiteModelError) as e:
            logger.error(str(e))
            tell("failed", error=str(e))
            return 2
        except Exception as e:  # one film's trouble must not stop the others
            failed += 1
            logger.error(f"{film.path.name}: {e}", exc_info=not isinstance(e, (OSError, RuntimeError, ValueError)))
            tell("failed", error=str(e) or type(e).__name__)
    return 1 if failed else 0


class _Events(logging.Handler):
    """The run for the window: one JSON object a line."""

    def __init__(self):
        super().__init__(logging.INFO)

    def send(self, event: Dict) -> None:
        print(EVENT + json.dumps(event), flush=True)

    def emit(self, record: logging.LogRecord) -> None:
        text = record.getMessage()
        stage = re.fullmatch(r"(.+): (\d+)%", text)
        if stage:
            self.send({"event": "stage", "stage": stage[1], "percent": int(stage[2])})
        self.send({"event": "log", "text": text, "level": record.levelname})


def _only_run():
    """Two runs at once would need twice the GPU's memory. The open file is the lock; None when another run has it."""
    folder = cache_root() / "run"
    folder.mkdir(parents=True, exist_ok=True)
    lock = open(folder / "lock", "w")
    if sys.platform == "win32":
        import msvcrt

        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            lock.close()
            return None
    return lock


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="whisperjav", description="Japanese films to Chinese subtitles, offline.")
    parser.add_argument("input", nargs="+", help="films, or folders of films")
    parser.add_argument("--mode", choices=(QUALITY, LITE), default=QUALITY,
                        help="quality-zh: the best Chinese, needs a GPU; lite: seconds, on any PC (default: %(default)s)")
    parser.add_argument("--languages", default=DEFAULT_LANGUAGES,
                        help="comma-separated: zh-hant, zh-hans, ja, and en with lite (default: %(default)s)")
    parser.add_argument("--output-dir", type=Path, help="where to write (default: beside each film)")
    parser.add_argument("--overwrite", action="store_true", help="write subtitle files again that are there already")
    parser.add_argument("--lite-model", choices=sorted(SPEECH_MODELS), default=DEFAULT_SPEECH_MODEL,
                        help="the speech model of lite (default: %(default)s)")
    parser.add_argument("--events", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    languages = list(dict.fromkeys(args.languages.replace(" ", "").lower().split(",")))
    unknown = [code for code in languages if code not in LANGUAGES[args.mode]]
    if unknown:
        parser.error(f"--mode {args.mode} does not write {', '.join(unknown)}")

    # FFmpeg of the installed WhisperJAV is not on the PATH by itself
    os.environ["PATH"] = str(Path(sys.prefix) / "Library" / "bin") + os.pathsep + os.environ.get("PATH", "")
    lock = _only_run()
    logger.setLevel(logging.INFO)
    events = _Events() if args.events else None
    handlers: List[logging.Handler] = [events or logging.StreamHandler()]
    if lock:
        handlers.append(logging.FileHandler(cache_root() / "run" / "last-run.log", "w", encoding="utf-8"))
        handlers[-1].setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    for handler in handlers:
        logger.addHandler(handler)
    try:
        if not lock:
            logger.error("WhisperJAV is already running")
            return 2
        films = films_from_stdin() if args.input == ["-"] else find_films(args.input)
        if not films:
            logger.error("No film found")
            return 1
        return run(films, args.mode, languages, args.output_dir and Path(os.path.abspath(args.output_dir)),
                   args.overwrite, args.lite_model, events.send if events else lambda event: None)
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()
        if lock:
            lock.close()
