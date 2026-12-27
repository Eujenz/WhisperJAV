"""Lite's speech models on the utterance sets: character error rate, and how well the first word is timed.

    python docs/research/lite_mode/score_speech.py WORK [tiny] [small]      # from the repository root
    WORK is the folder that make_test_film.py filled. Whole films are scored with subeval; see README.md.
    Needs the folder subeval of commit 358e7486; it is no longer in the repository.
"""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from subeval.normalize import normalizer  # noqa: E402
from whisperjav.lite.models import SPEECH_MODELS, speech_files  # noqa: E402
from whisperjav.lite.speech import SpeechRecogniser  # noqa: E402


def distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return row[-1]


def stretches(sound: np.ndarray) -> list:
    """Where somebody is heard, by loudness alone: (start, end) in seconds, parted by at least 0.5 s of quiet."""
    level = 20 * np.log10(np.sqrt(np.convolve(sound ** 2, np.ones(320) / 320, "same")[::160]) + 1e-6)
    quiet, loud = np.percentile(level, 5), np.percentile(level, 95)
    if loud - quiet < 25:
        return []
    edges = np.flatnonzero(np.diff((level > quiet + (loud - quiet) * 0.4).astype(int), prepend=0, append=0))
    found = []
    for start, end in edges.reshape(-1, 2):
        if end - start < 4:
            continue
        if found and start - found[-1][1] < 50:
            found[-1][1] = end
        else:
            found.append([start, end])
    return [(start / 100, end / 100) for start, end in found if end - start >= 30]


def start_errors(sound: np.ndarray, tokens: list) -> list:
    """First word of every stretch minus the start of the stretch, in seconds."""
    words = [t for t in tokens if t.text.strip() not in ("", "。", "、", "？", "！")]
    heard, errors = stretches(sound), []
    for i, (start, end) in enumerate(heard):
        after = (heard[i - 1][1] + start) / 2 - 0.1 if i else 0
        before = (end + heard[i + 1][0]) / 2 - 0.1 if i + 1 < len(heard) else float("inf")
        first = next((t for t in words if after <= t.start < before), None)
        if first and start > 0.5:
            errors.append(first.start - start)
    return errors


def main() -> None:
    work, names = Path(sys.argv[1]), sys.argv[2:] or list(SPEECH_MODELS)
    clean = normalizer()
    for name in names:
        # One clip on each core: the recogniser itself would leave all but one idle on clips this short.
        recognise = SpeechRecogniser(*speech_files(name), SPEECH_MODELS[name].max_chunk_s, workers=1)
        for tag in ("jvnv", "fleurs"):
            rows = json.loads((work / f"{tag}.json").read_text(encoding="utf-8"))
            sounds = dict(np.load(work / f"{tag}.npz"))
            with ThreadPoolExecutor(os.cpu_count()) as pool:
                results = list(pool.map(recognise, [sounds[row["id"]] for row in rows]))
            wrong = characters = 0
            errors = []
            for row, tokens in zip(rows, results):
                said, written = clean(row["text"]), clean("".join(t.text for t in tokens))
                wrong, characters = wrong + distance(said, written), characters + len(said)
                errors += start_errors(sounds[row["id"]], tokens)
            low, middle, high = np.percentile(errors, [10, 50, 90])
            print(f"{name:5s} {tag:6s} CER {wrong / characters:6.2%}   start of the first word: median {middle:+.2f} s, "
                  f"8 of 10 between {low:+.2f} and {high:+.2f} s ({len(errors)} places)", flush=True)


if __name__ == "__main__":
    main()
