"""Build the test material of the lite mode study: two sets of utterances and a synthetic film with exact times.

    python make_test_film.py WORK            # downloads about 1.3 GB into WORK/data the first time
    needs: numpy, soundfile, pyarrow, and FFmpeg on the PATH

Writes to WORK: jvnv.npz/.json (200 emotional utterances), fleurs.npz/.json (120 read sentences), film_noisy.wav and
film_clean.wav (18.25 min: 110 of the emotional utterances at changing loudness, with pauses of 0.25-14 s, in pink noise
at 12 or 35 dB), ref/film_noisy.srt (what is said, and when) and long.wav (film_noisy seven times over, 2 h 7 min).
Everything follows from the fixed seed. The audio is not kept in the repository; see README.md for its licences.
"""

import hashlib
import json
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

RATE = 16000
HUB = "https://huggingface.co/datasets/"
JVNV = HUB + "asahi417/jvnv-emotional-speech-corpus/resolve/3b6c3794754e9e514766e898f69604a0f7417218/data/"
JVNV_TEXT = HUB + "litagin/jvnv_corpus_v1_no_nv/resolve/0ca4908ee5b9610bc3b739e1e67dff6120df0675/"
FLEURS = HUB + "google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/ja_jp/"
FILES = {  # name: (address, SHA-256)
    "jvnv0.parquet": (JVNV + "test-00000-of-00005.parquet",
                      "e60ecbd079d1817be0b3e94362867768e2a016c5c0d66a824b97f61974c02bd5"),
    "jvnv2.parquet": (JVNV + "test-00002-of-00005.parquet",
                      "ef38610c69004fe704c5b60db79e4c288365aaf48203b99969a4913239a08f77"),
    # The transcripts without the cries and sighs, which the audio still has.
    "jvnv.csv": (JVNV_TEXT + "transcription_no_nv.csv",
                 "d324571170f7f701fa7f4429995f75e94e73dc0214de45ea1322dfb9f72725a4"),
    "fleurs_test.tar.gz": (FLEURS + "audio/test.tar.gz",
                           "5de465fa7aaafc4e2c13aba44771550b8cd2dd29bb9b265daeb6d92ca8e0c136"),
    "fleurs_test.tsv": (FLEURS + "test.tsv", "5dd9643511437414681ad3f23508596c621cdf78978724a09f1f06fefe9d300b"),
}
FILM_NOISY_SHA256 = "309b7c19b8382090ab73ba8939261e0c7c80666931991cd494737c2d36d9c2da"  # with FFmpeg 8 on Windows


def sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, (address, expected) in FILES.items():
        target = folder / name
        if not target.exists():
            print("downloading", name, flush=True)
            urllib.request.urlretrieve(address, target)
        if sha256(target) != expected:
            raise SystemExit(f"{target} is not the file this study used")


def decode(data: bytes) -> np.ndarray:
    done = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "pipe:1"],
                          input=data, capture_output=True, check=True)
    return np.frombuffer(done.stdout, np.float32)


def emotional(folder: Path, rng) -> list:
    with open(folder / "jvnv.csv", encoding="utf-8") as f:
        texts = dict(line.strip().split("|", 1) for line in f if "|" in line)
    rows = []
    for name in ("jvnv0.parquet", "jvnv2.parquet"):
        for row in pq.read_table(folder / name).to_pylist():
            clip = row["audio"]["path"].split("/")[-1][:-4]  # speaker_emotion_session_number
            text = texts.get(clip.split("_", 1)[1])
            if row["session"] != "free" and text:
                rows.append((clip, row["audio"]["bytes"], text))
    return [rows[i] for i in rng.permutation(len(rows))[:200]]


def read_sentences(folder: Path, rng) -> list:
    with open(folder / "fleurs_test.tsv", encoding="utf-8") as f:
        texts = {columns[1]: columns[2] for columns in (line.rstrip("\n").split("\t") for line in f)}
    names = sorted(texts)
    wanted = {names[i] for i in rng.permutation(len(names))[:120]}
    with tarfile.open(folder / "fleurs_test.tar.gz") as archive:
        return [(name[:-4], archive.extractfile(member).read(), texts[name]) for member in archive
                if (name := member.name.split("/")[-1]) in wanted]


def save_set(work: Path, tag: str, items: list) -> list:
    sounds = {name: decode(data) for name, data, _text in items}
    rows = [{"id": name, "text": text, "dur": len(sounds[name]) / RATE} for name, _data, text in items]
    np.savez(work / f"{tag}.npz", **sounds)
    (work / f"{tag}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"{tag}: {len(rows)} utterances, {sum(r['dur'] for r in rows) / 60:.1f} min", flush=True)
    return [(sounds[r["id"]], r["text"]) for r in rows]


def trim(sound: np.ndarray) -> np.ndarray:
    """Without the silence at both ends."""
    loudness = np.sqrt(np.convolve(sound ** 2, np.ones(400) / 400, "same"))[::160]
    loud = np.flatnonzero(loudness > max(loudness.max() * 0.03, 1e-4))
    return sound[max(0, loud[0] * 160 - 160):min(len(sound), loud[-1] * 160 + 160)]


def stamp(seconds: float) -> str:
    whole = int(seconds)
    return f"{whole // 3600:02d}:{whole // 60 % 60:02d}:{whole % 60:02d},{int(seconds % 1 * 1000):03d}"


def film(work: Path, utterances: list, rng) -> None:
    parts, lines, at = [], [], 0
    for sound, text in utterances:
        pauses = [rng.uniform(0.25, 0.8), rng.uniform(0.8, 3), rng.uniform(3, 14)]
        pause = int(rng.choice(pauses, p=[0.45, 0.4, 0.15]) * RATE)
        spoken = (trim(sound) * rng.uniform(0.25, 1.0)).astype(np.float32)
        parts += [np.zeros(pause, np.float32), spoken]
        at += pause
        lines.append((at / RATE, (at + len(spoken)) / RATE, text))
        at += len(spoken)
    speech = np.concatenate(parts)
    spectrum = np.fft.rfft(rng.standard_normal(len(speech)))
    spectrum[1:] /= np.sqrt(np.arange(1, len(spectrum)))
    noise = np.fft.irfft(spectrum, len(speech)).astype(np.float32)
    noise /= noise.std()
    level = np.sqrt(np.mean(speech[np.abs(speech) > 1e-3] ** 2))
    subtitles = "\n".join(f"{i}\n{stamp(start)} --> {stamp(end)}\n{text}\n"
                          for i, (start, end, text) in enumerate(lines, 1))
    (work / "ref").mkdir(exist_ok=True)
    for tag, snr in (("film_clean", 35), ("film_noisy", 12)):
        mixed = speech + noise * level * 10 ** (-snr / 20)
        mixed /= max(1, np.abs(mixed).max() / 0.95)
        sf.write(work / f"{tag}.wav", mixed, RATE, subtype="PCM_16")
        (work / "ref" / f"{tag}.srt").write_text(subtitles, encoding="utf-8", newline="\n")
    once, _rate = sf.read(work / "film_noisy.wav", dtype="int16")
    sf.write(work / "long.wav", np.tile(once, 7), RATE, subtype="PCM_16")
    print(f"film: {len(speech) / RATE / 60:.2f} min, {len(lines)} lines")


def main() -> None:
    work = Path(sys.argv[1])
    fetch(work / "data")
    rng = np.random.default_rng(7)
    clips, sentences = emotional(work / "data", rng), read_sentences(work / "data", rng)
    utterances = save_set(work, "jvnv", clips)
    save_set(work, "fleurs", sentences)
    film(work, utterances[:110], rng)
    same = sha256(work / "film_noisy.wav") == FILM_NOISY_SHA256
    print("film_noisy.wav is", "the film of the study, bit for bit" if same else
          "not bit for bit the film of the study (another FFmpeg or NumPy?); expect small differences")


if __name__ == "__main__":
    main()
