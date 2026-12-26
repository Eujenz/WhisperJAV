"""The model files of WhisperJAV Lite, pinned by address and SHA-256: download, check, shrink, keep.

They live in ~/.cache/whisperjav/lite (or WHISPERJAV_LITE_DIR). The speech models are published as float32 ONNX; the
download is shrunk once (onnx_wire.shrink) and only the small file is kept. The translation models are kept as Mozilla
publishes them, unpacked. HF_ENDPOINT (a mirror) and HF_HUB_OFFLINE / --offline are honoured.
"""

import gzip
import hashlib
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

MOZILLA = "https://storage.googleapis.com/moz-fx-translations-data--303e-prod-translations-data/models"
RECIPE = 1  # raise it when onnx_wire's output changes: the shrunk files are then made again
Log = Callable[[str], None]


class LiteModelError(RuntimeError):
    """A model file could not be fetched or is damaged."""


@dataclass(frozen=True)
class Remote:
    path: str       # below the site's root
    sha256: str     # of the unpacked file
    size: int       # bytes to download


@dataclass(frozen=True)
class SpeechModel:
    name: str
    label: str
    repo: str
    revision: str
    onnx: Remote
    block: int          # weights that share a scale: more is smaller and less exact
    max_chunk_s: float  # the longest piece of audio given to the model at once


@dataclass(frozen=True)
class TranslationModel:
    name: str
    files: Dict[str, Remote]


_TOKENS = Remote("tokenizer.json", "f604c2935adb455b6b5b66bb17ea9527f0b6e880cf26e3158a0c10a1709ac8e6", 395276)

SPEECH_MODELS = {m.name: m for m in (
    SpeechModel("tiny", "Kitsune-Transcribe P-0.05B", "Multy123/kitsune-transcribe-p0.05b-ja",
                "d6c8921d7707f4050b1e9e3531b91c610f493453",
                Remote("onnx/model.onnx", "fad757a1a9248bf91ca4e97382a078b20dd54c9a9b27f0ee6bb626c398379517", 208897289),
                block=64, max_chunk_s=12.0),
    SpeechModel("small", "Kitsune-Transcribe P-0.1B", "Multy123/kitsune-transcribe-p0.1b-ja",
                "283a8b91bcb2bf12ffafa03db3213c9f84aa8ad7",
                Remote("onnx/model.onnx", "960086b30be8dc8f67402db0eb00eadf9de3095b2aeb407788bb82ddd6f7717a", 394106857),
                block=32, max_chunk_s=8.0),
)}
DEFAULT_SPEECH_MODEL = "tiny"
SPEECH_LICENCE = "CC BY-NC 4.0, non-commercial use only; Kitsune-Transcribe by Multy123, from NVIDIA Parakeet (CC BY 4.0)"

_JA_EN = "ja-en/cjk_retrain_base-memory_NLRJLD_pQFyrvgKtbie2nA/exported"
_EN_HANT = "en-zh_hant/zh_hant_llmaat_finetune10M_qe8_f2_aQ8azdOMQOSBVjBDOVDIZQ/exported"
_EN_HANS = "en-zh/llmaat_finetune10M_qe8_f2_ByQcSxGXQRqGi-UTxYE43g/exported"
TRANSLATION_MODELS = {m.name: m for m in (
    TranslationModel("ja-en", {
        "model": Remote(f"{_JA_EN}/model.jaen.intgemm.alphas.bin.gz",
                        "3a603e20bfe1be86071913f9e23ab5129075bc0a8490151020ac4821e4f17302", 32577435),
        "source": Remote(f"{_JA_EN}/vocab.jaen.spm.gz",
                         "5cb217758bae05877bb3f0c2f612e4e7c1e4cb03c10db11f4a47098d7ae62919", 0)}),
    TranslationModel("en-zh-hant", {
        "model": Remote(f"{_EN_HANT}/model.enzh_hant.intgemm.alphas.bin.gz",
                        "559ab90d723a58c1f1e2ab7cc12137bc667af5ba3e325e3eb30b5cdc930db520", 0),
        "source": Remote(f"{_EN_HANT}/srcvocab.enzh_hant.spm.gz",
                         "2266df70492162a249ab1c0154f929bd6098b246544c666c1a0d5a24dde7d2ea", 0),
        "target": Remote(f"{_EN_HANT}/trgvocab.enzh_hant.spm.gz",
                         "22b91a4436d70b91ab8777c677252ab5fae2bc284d71f977df5206c110e3444c", 0)}),
    TranslationModel("en-zh-hans", {
        "model": Remote(f"{_EN_HANS}/model.enzh.intgemm.alphas.bin.gz",
                        "4e5accc141373565ddc8fa1565bceaa8d0c3482a82cab8131c719ebcc6c2157c", 0),
        "source": Remote(f"{_EN_HANS}/srcvocab.enzh.spm.gz",
                         "bd9b65504acc6d9726dd281f7defc2adb7c2c22d0688fe2f84697de25197c8c5", 0),
        "target": Remote(f"{_EN_HANS}/trgvocab.enzh.spm.gz",
                         "aded6993c36e440284d11cec3f6b8aef9c0e43188a772d80be342a713adf223d", 0)}),
)}


def cache_dir() -> Path:
    return Path(os.environ.get("WHISPERJAV_LITE_DIR") or Path.home() / ".cache" / "whisperjav" / "lite")


def _offline() -> bool:
    return any(os.environ.get(name, "").upper() in ("1", "ON", "YES", "TRUE")
               for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"))


def _sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _download(url: str, sha256: str, target: Path) -> None:
    """``url`` into ``target`` (unpacked when it ends in .gz), checked against ``sha256`` of the unpacked file."""
    if _offline():
        raise LiteModelError(f"{target.name} is not on this PC and offline mode is on. Run once without --offline.")
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=60) as response, open(target, "wb") as out:
            shutil.copyfileobj(gzip.open(response) if url.endswith(".gz") else response, out, 1 << 20)
    except (OSError, EOFError) as e:
        raise LiteModelError(f"Could not download {url}: {e}") from e
    if _sha256(target) != sha256:
        raise LiteModelError(f"{url}: the download is damaged (its SHA-256 is not the expected one). Try again.")


def _keep(source: Path, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    os.replace(source, target)  # the file appears whole or not at all
    return target


def fetch(url: str, sha256: str, target: Path) -> Path:
    """``url`` as the file ``target``, checked; it appears whole or not at all."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        _download(url, sha256, Path(temp) / "file")
        return _keep(Path(temp) / "file", target)


def speech_files(name: str, log: Optional[Log] = None) -> Tuple[Path, Path]:
    """(model, tokenizer.json) of a speech model, fetched and shrunk on first use."""
    model = SPEECH_MODELS[name]
    folder = cache_dir()
    onnx = folder / f"speech-{name}-b{model.block}-r{RECIPE}.onnx"
    tokens = folder / "speech-tokenizer.json"
    site = f"{os.environ.get('HF_ENDPOINT', 'https://huggingface.co').rstrip('/')}/{model.repo}/resolve/{model.revision}"
    if onnx.exists() and tokens.exists():
        return onnx, tokens
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        if not tokens.exists():
            _download(f"{site}/{_TOKENS.path}", _TOKENS.sha256, Path(temp) / "tokens")
            _keep(Path(temp) / "tokens", tokens)
        if not onnx.exists():
            from whisperjav.lite.onnx_wire import shrink
            if log:
                log(f"First use: downloading {model.label} ({model.onnx.size / 1e6:.0f} MB, once). "
                    f"Licence: {SPEECH_LICENCE}.")
            full, small = Path(temp) / "full.onnx", Path(temp) / "small.onnx"
            _download(f"{site}/{model.onnx.path}", model.onnx.sha256, full)
            small.write_bytes(shrink(full.read_bytes(), model.block))
            _keep(small, onnx)
            if log:
                log(f"Shrunk to {onnx.stat().st_size / 1e6:.0f} MB; the download is deleted.")
    return onnx, tokens


def translation_files(name: str, log: Optional[Log] = None) -> Dict[str, Path]:
    """The unpacked files of a translation model ("model", "source", and "target" when it has its own)."""
    folder, found = cache_dir(), {}
    for key, remote in TRANSLATION_MODELS[name].files.items():
        target = folder / f"{name}-{key}-{remote.sha256[:12]}.bin"
        if not target.exists():
            if log and key == "model":
                log(f"First use: downloading the {name} translation model (about 33 MB, once). "
                    "Licence: MPL 2.0, Mozilla Firefox Translations.")
            fetch(f"{MOZILLA}/{remote.path}", remote.sha256, target)
        found[key] = target
    return found
