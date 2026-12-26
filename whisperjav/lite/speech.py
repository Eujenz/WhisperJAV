"""Audio to timed Japanese text with a CTC model: no decoder loop, no separate speech detector.

The film is cut at its quietest points into pieces of at most ``max_chunk_s``, one for each core at a time. The model
gives one symbol, or nothing, for every 80 ms, so the same pass says what was said, when, and where nobody speaks. A CTC model cannot fall into a repetition loop, Whisper's main failure on this material.
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np

from whisperjav.lite.onnx_wire import widen

SAMPLE_RATE = 16000
HOP = 160            # 10 ms
FRAMES_PER_STEP = 8  # the model's output step: 80 ms
STEP_S = HOP * FRAMES_PER_STEP / SAMPLE_RATE
EARLY_S = 0.25       # the model writes a word about this long before it sounds (median of 500 onsets: 0.3 s)
MELS = 80
_FFT, _WINDOW = 512, 400
_WIDE_MARKS = str.maketrans("?!", "？！")
_BLOCK = 4096        # frames per block of the spectrogram


@dataclass(frozen=True)
class Token:
    text: str
    start: float
    end: float


# ---------------------------------------------------------------- features (as NVIDIA NeMo's, which trained the model)
def _mel_filters() -> np.ndarray:
    """Slaney mel filters, [257, 80], as librosa.filters.mel(sr=16000, n_fft=512, n_mels=80)."""
    log_step = np.log(6.4) / 27

    def to_hz(mel):
        return np.where(mel < 15, mel * 200 / 3, 1000 * np.exp(log_step * (mel - 15)))

    top = 15 + np.log(SAMPLE_RATE / 2 / 1000) / log_step
    edges = to_hz(np.linspace(0, top, MELS + 2))
    bins = np.linspace(0, SAMPLE_RATE / 2, _FFT // 2 + 1)[:, None]
    rising = (bins - edges[:-2]) / (edges[1:-1] - edges[:-2])
    falling = (edges[2:] - bins) / (edges[2:] - edges[1:-1])
    return (np.maximum(0, np.minimum(rising, falling)) * 2 / (edges[2:] - edges[:-2])).astype(np.float32)


_FILTERS = _mel_filters()
_TAPER = np.pad(np.hanning(_WINDOW), (_FFT - _WINDOW) // 2).astype(np.float32)


def log_mel(audio: np.ndarray, workers: int = 8) -> np.ndarray:
    """The log mel spectrogram of 16 kHz audio (int16, or float32 between -1 and 1), [frames, 80], 100 frames a second;
    not yet normalised. Worked out in blocks, so that a long film is never in memory a second time as float32."""
    out = np.empty((len(audio) // HOP, MELS), np.float32)
    unit = np.float32(1 / 32768 if audio.dtype == np.int16 else 1)

    def block(at: int) -> None:
        frames = min(_BLOCK, len(out) - at)
        first = at * HOP - _FFT // 2                   # the block's first sample; before the start there is silence
        samples = np.zeros((frames - 1) * HOP + _FFT + 1, np.float32)  # and one sample more, for the pre-emphasis
        have = audio[max(0, first - 1):first + len(samples) - 1]
        skipped = max(0, 1 - first)
        samples[skipped:skipped + len(have)] = have * unit
        emphasised = samples[1:] - np.float32(0.97) * samples[:-1]
        if skipped + len(have) < len(samples):
            emphasised[skipped + len(have) - 1:] = 0   # past the end there is silence too
        windows = np.lib.stride_tricks.sliding_window_view(emphasised, _FFT)[::HOP]
        spectrum = np.fft.rfft(windows * _TAPER, axis=1)
        power = spectrum.real ** 2 + spectrum.imag ** 2
        out[at:at + frames] = np.log(power.astype(np.float32) @ _FILTERS + 2.0 ** -24)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(block, range(0, len(out), _BLOCK)))
    return out


def normalise(features: np.ndarray) -> np.ndarray:
    return (features - features.mean(0)) / (features.std(0, ddof=1) + 1e-5)


# ---------------------------------------------------------------- cutting
def cut_points(mel: np.ndarray, max_chunk_s: float, min_chunk_s: Optional[float] = None) -> List[Tuple[int, int]]:
    """Frame ranges covering the whole film, each cut at the quietest 0.2 s between ``min_chunk_s`` and
    ``max_chunk_s`` after the last cut."""
    total, longest = len(mel), int(max_chunk_s * 100)
    if total < 2 * FRAMES_PER_STEP:
        return []
    shortest = int((min_chunk_s if min_chunk_s is not None else max_chunk_s * 0.4) * 100)
    loudness = np.convolve(mel.mean(1), np.ones(20) / 20, "same")
    ranges, start = [], 0
    while total - start > longest:
        cut = start + shortest + int(loudness[start + shortest:start + longest].argmin())
        ranges.append((start, cut))
        start = cut
    if total - start >= 2 * FRAMES_PER_STEP:
        ranges.append((start, total))
    return ranges


# ---------------------------------------------------------------- the model
class SpeechRecogniser:
    def __init__(self, model: Path, tokenizer: Path, max_chunk_s: float, workers: Optional[int] = None):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.log_severity_level = 3
        # Each piece keeps to one core and the pieces run side by side: about twice as fast as one piece at a time on
        # all cores, and nothing is padded.
        options.intra_op_num_threads = 1
        self.workers = workers or os.cpu_count() or 4
        self.session = ort.InferenceSession(widen(Path(model).read_bytes()), options, providers=["CPUExecutionProvider"])
        features, mask = self.session.get_inputs()
        self._inputs = features.name, mask.name
        self._mask_type = np.bool_ if "bool" in mask.type else np.int64
        vocabulary = json.loads(Path(tokenizer).read_text(encoding="utf-8"))["model"]["vocab"]
        self.symbols = [""] * (len(vocabulary) + 1)  # the last one is CTC's blank
        for symbol, index in vocabulary.items():
            self.symbols[index] = "" if symbol == "<unk>" else symbol.replace("▁", " ").translate(_WIDE_MARKS)
        self.max_chunk_s = max_chunk_s

    def __call__(self, audio: np.ndarray, progress: Optional[Callable[[float], None]] = None) -> List[Token]:
        """What is said in 16 kHz mono audio (int16 or float32)."""
        mel = log_mel(audio)
        ranges = cut_points(mel, self.max_chunk_s)
        tokens: List[Token] = []
        with ThreadPoolExecutor(self.workers) as pool:
            for (_start, end), found in zip(ranges, pool.map(lambda r: self._piece(mel, *r), ranges)):
                tokens.extend(found)
                if progress:
                    progress(end / len(mel))
        return tokens

    def _piece(self, mel: np.ndarray, start: int, end: int) -> List[Token]:
        """The tokens between two frames. Giving the model some sound beyond the cuts was tried and was worse: its
        timing near an edge is loose, so words at the cuts were lost."""
        features = normalise(mel[start:end])
        mask = np.ones((1, len(features)), self._mask_type)
        logits = self.session.run(None, dict(zip(self._inputs, (features[None], mask))))[0][0]
        return self._decode(logits, start / 100)

    def _decode(self, logits: np.ndarray, offset: float) -> List[Token]:
        """Greedy CTC: the best symbol of every step, repeats joined, blanks dropped."""
        best = logits.argmax(1)
        edges = np.flatnonzero(np.diff(best, prepend=-1, append=-1))
        spans = [(self.symbols[best[a]], a, b) for a, b in zip(edges, edges[1:]) if self.symbols[best[a]]]
        # Silence at the start of a piece can leave its first word on step 0, far from the rest of the sentence.
        if len(spans) > 1 and spans[0][1] == 0 and spans[0][0].strip():
            step = max(0, min(spans[1][1] - 3, len(best)))
            spans[0] = (spans[0][0], step, step + 1)
        return [Token(text, float(offset + a * STEP_S + EARLY_S), float(offset + b * STEP_S + EARLY_S))
                for text, a, b in spans]
