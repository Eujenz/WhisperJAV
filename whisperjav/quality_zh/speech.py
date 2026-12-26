"""Audio to Japanese text with the two big models, on the GPU through CrispASR.

Audio is 16 kHz mono int16 throughout and widened piece by piece: a long film is never in memory twice as float32.
A model is closed before the next one is opened, so one of them at a time has the GPU's memory.
"""

import re
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from whisperjav.lite.subtitles import Line

SAMPLE_RATE = 16000
VAD_BLOCK_S = 600      # speech is looked for in blocks of this length
GROUP_S = 60           # speech given to Whisper at once; the silence between is left out
GROUP_PAUSE_S = 30     # a pause this long starts a new group
SECOND_LISTEN_S = 27   # the second listen: within one of Whisper's 30 s windows
BREAK_S = 0.8          # silence between the pieces of a second listen
DECODING = {"no_context": True, "print_progress": False, "print_realtime": False, "n_threads": 4}
Span = Tuple[float, float]
Progress = Optional[Callable[[float], None]]


def _seconds(audio: np.ndarray, start: float, end: float) -> np.ndarray:
    """The audio between two times as float32, at least a second long."""
    piece = audio[int(max(0.0, start) * SAMPLE_RATE):int(end * SAMPLE_RATE)].astype(np.float32) / 32768
    return np.pad(piece, (0, max(0, SAMPLE_RATE - len(piece))))


def speech_spans(audio: np.ndarray) -> List[Span]:
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    spans, block = [], VAD_BLOCK_S * SAMPLE_RATE
    for at in range(0, len(audio), block):
        piece = audio[at:at + block].astype(np.float32) / 32768
        spans += [((s["start"] + at) / SAMPLE_RATE, (s["end"] + at) / SAMPLE_RATE)
                  for s in get_speech_timestamps(piece, VadOptions())]
    return spans


def group_spans(spans: Sequence[Span]) -> List[List[Span]]:
    groups, length = [], 0.0
    for start, end in spans:
        if not groups or length + end - start > GROUP_S or start - groups[-1][-1][1] > GROUP_PAUSE_S:
            groups.append([])
            length = 0.0
        groups[-1].append((start, end))
        length += end - start
    return groups


def in_film_time(start: float, end: float, group: Sequence[Span]) -> Span:
    """Times in the joined audio of ``group`` as times in the film."""
    offsets = np.cumsum([0.0] + [e - s for s, e in group])
    last = len(group) - 1
    k = min(int(np.searchsorted(offsets, start, "right")) - 1, last)
    if k < last and offsets[k + 1] - start < 0.35 and end > offsets[k + 1] + 0.2:
        k += 1  # Whisper's start is a little early: the line belongs to the next piece
    film_start = group[k][0] + max(0.0, start - offsets[k])
    j = min(max(k, int(np.searchsorted(offsets, end - 0.05, "right")) - 1), last)
    film_end = group[j][0] + min(end, offsets[j + 1]) - offsets[j]
    if film_end - film_start > end - start + 2:  # it would stay up through a silence that was left out
        film_end = min(group[k][1] + 0.3, film_start + 7)
    return float(film_start), float(max(film_end, film_start + 0.6))


class WhisperListener:
    """Whisper large-v2, greedy."""

    def __init__(self, model: Path):
        import crispasr

        from whisperjav.crispasr import native_log

        native_log.quiet_debug_lines(crispasr)
        self._model = crispasr.CrispASR(str(model))

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self._model.close()

    def _hear(self, pcm: np.ndarray) -> List[Line]:
        try:
            found = self._model.transcribe_pcm(pcm, language="ja", decode_options=dict(DECODING))
            return [Line(s.start, s.end, s.text.strip()) for s in found if s.text.strip()]
        except UnicodeDecodeError:
            # Whisper wrote half a character and the binding refuses the whole piece. The result is still in the
            # library: read it again without that character.
            lib, context = self._model._lib, self._model._ctx
            lines = [Line(lib.whisper_full_get_segment_t0(context, i) / 100,
                          lib.whisper_full_get_segment_t1(context, i) / 100,
                          lib.whisper_full_get_segment_text(context, i).decode("utf-8", "ignore").strip())
                     for i in range(lib.whisper_full_n_segments(context))]
            return [line for line in lines if line.text]

    def listen(self, audio: np.ndarray, spans: Sequence[Span], progress: Progress = None) -> List[Line]:
        lines, groups = [], group_spans(spans)
        for i, group in enumerate(groups, 1):
            joined = np.concatenate([_seconds(audio, s, e)[:max(1, int((e - s) * SAMPLE_RATE))] for s, e in group])
            for line in self._hear(np.pad(joined, (0, max(0, SAMPLE_RATE - len(joined))))):
                lines.append(Line(*in_film_time(line.start, line.end, group), line.text))
            if progress:
                progress(i / len(groups))
        return lines

    def listen_again(self, audio: np.ndarray, spans: Sequence[Span]) -> List[Line]:
        """The places where another model heard a sentence and this one wrote nothing, several in one window."""
        windows, length = [], 0.0
        for start, end in spans:
            if not windows or length + end - start + BREAK_S > SECOND_LISTEN_S:
                windows.append([])
                length = 0.0
            windows[-1].append((start, end))
            length += end - start + BREAK_S
        lines = []
        for window in windows:
            pieces, offsets, at = [], [], 0
            for start, end in window:
                piece = np.concatenate([audio[int(max(0.0, start) * SAMPLE_RATE):int(end * SAMPLE_RATE)]
                                        .astype(np.float32) / 32768, np.zeros(int(BREAK_S * SAMPLE_RATE), np.float32)])
                offsets.append(at / SAMPLE_RATE)
                pieces.append(piece)
                at += len(piece)
            for line in self._hear(np.concatenate(pieces)):
                middle = (line.start + min(line.end, line.start + 1)) / 2
                k = max(0, int(np.searchsorted(offsets, middle, "right")) - 1)
                start, end = window[k]
                film_start = start + max(0.0, line.start - offsets[k])
                if film_start < end:
                    film_end = min(start + line.end - offsets[k], end)
                    lines.append(Line(film_start, max(film_end, film_start + 0.6), line.text))
        return lines


def _letters(text: str) -> str:
    return re.sub(r"[。、？！\sあうんはっぁー]", "", text)


def unheard_spans(heard: Sequence[Line], small: Sequence[Line]) -> List[Span]:
    """Where the small model has a sentence and ``heard`` has nothing."""
    spans: List[Span] = []
    for line in small:
        if len(_letters(line.text)) < 4 or any(h.start - 0.5 < line.end and h.end + 0.5 > line.start for h in heard):
            continue
        start, end = line.start - 0.6, line.end + 0.6
        if spans and start - spans[-1][1] < 1.5:
            spans[-1] = (spans[-1][0], end)
        else:
            spans.append((start, end))
    return spans


def sentence_spans(small: Sequence[Line]) -> List[Span]:
    """The small model's lines as pieces for Qwen, the parts of one sentence joined, each short enough to be one
    subtitle: Qwen gives text without times."""
    spans: List[Span] = []
    for line in small:
        if len(_letters(line.text)) < 2:
            continue
        if spans and line.start - spans[-1][1] < 0.35 and line.end - spans[-1][0] < 6:
            spans[-1] = (spans[-1][0], line.end)
        else:
            spans.append((line.start, line.end))
    return spans


def listen_with_qwen(model: Path, audio: np.ndarray, spans: Sequence[Span], progress: Progress = None) -> List[Line]:
    from whisperjav.crispasr.engine import BindingEngine

    engine, lines = BindingEngine(model, "qwen3", use_gpu=True, label="Qwen3-ASR"), []
    engine.open()
    try:
        for i, (start, end) in enumerate(spans, 1):
            text = "".join(s.text for s in engine.transcribe(_seconds(audio, start - 0.3, end + 0.3))).strip()
            lines.append(Line(start, end, text))
            if progress:
                progress(i / len(spans))
    finally:
        engine.close()
    return lines
