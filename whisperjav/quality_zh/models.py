"""The files of --mode quality-zh, pinned and checked by SHA-256. Everything is fetched on first use only.

The models go through WhisperJAV's CrispASR downloader (crispasr/install.py): Hugging Face cache, resumed downloads,
a check of the free space, --offline, and WHISPERJAV_CRISPASR_MODEL_DIR for files put there by hand.
"""

import os
import shutil
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence

from whisperjav.crispasr import install
from whisperjav.crispasr.errors import CrispASRSetupError
from whisperjav.crispasr.manifest import ModelFile
from whisperjav.lite.models import fetch

WHISPER = ModelFile(
    "whisper-large-v2-q8", "Whisper large-v2 (q8_0)", "whisper", "ggerganov/whisper.cpp", "ggml-large-v2-q8_0.bin",
    "5359861c739e955e79d9a303bcbc70fb988958b1", 1_656_129_691,
    "fef54e6d898246a65c8285bfa83bd1807e27fadf54d5d4e81754c47634737e8c", "MIT")
QWEN = ModelFile(
    "qwen3-asr-ja-anime", "Qwen3-ASR 1.7B ja-anime (q8_0)", "qwen3", "cstr/qwen3-asr-1.7b-ja-anime-GGUF",
    "qwen3-asr-1.7b-ja-anime-q8_0.gguf", "1906c1f812b598d5e9dae091c79656d73b41ec28", 2_506_725_376,
    "f173ceddb15b59177575a101491862bd362cd85f2e7a6bac811fbc53411596a1", "Apache-2.0")
SAKURA = ModelFile(
    "sakura-14b-qwen3-v2", "Sakura-14B-Qwen3-v2.0beta1 (IQ4_XS)", "llama",
    "SakuraLLM/Sakura-14B-Qwen3-v2.0beta1-GGUF", "sakura-14b-qwen3-v2.0beta1-iq4xs.gguf",
    "9f7a7de1a1d6a7cba69c8cbc9b8c781b3fe49a7b", 8_180_360_480,
    "5598266d5de45630227c9dff0d231a43378485863e9513cc5719dbb2722b5bf0", "CC BY-NC-SA 4.0, non-commercial use only")
MODELS = (WHISPER, QWEN, SAKURA)

LLAMA_VERSION = "b13718"
LLAMA_URL = (f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_VERSION}/"
             f"llama-{LLAMA_VERSION}-bin-win-vulkan-x64.zip")
LLAMA_SHA256 = "5d23e70dfc05201518b05ec7d5b3f475c8a068febf9faf86e79d6d717597f5af"
LLAMA_SERVER_ENV = "WHISPERJAV_LLAMA_SERVER"

# OpenCC's own tables for its "s2tw" conversion (Apache-2.0).
OPENCC = "https://raw.githubusercontent.com/BYVoid/OpenCC/ver.1.1.9/data/dictionary"
OPENCC_TABLES = {
    "STPhrases": "17fece21a28f3db2dc32397abd73d21ae73261c3f295fa6a3fe64b5e8d8b554b",
    "STCharacters": "ed1d268e0ad028511dcf5b0089faed0a980ad332449ec11d481ceefde6879f41",
    "TWVariants": "30e6f8395edbfdd74e293fd8b9c62105d787c849fbb208d2a7832eac696734d7",
}

NO_GPU_TEXT = ("--mode quality-zh needs a GPU that CrispASR can use: on the processor alone a film would take many "
               "hours. This PC: {reason}. Use --mode lite, which is made for the processor.")
NO_SERVER_TEXT = (f"--mode quality-zh needs llama.cpp's llama-server program. WhisperJAV downloads it on 64-bit "
                  f"Windows only; on this computer install llama.cpp, so that 'llama-server' is on the PATH, or set "
                  f"{LLAMA_SERVER_ENV} to the program.")
Log = Callable[[str], None]


@dataclass(frozen=True)
class Files:
    whisper: Path
    qwen: Path
    sakura: Optional[Path]  # None when only the Japanese transcript is wanted, like the two below
    server: Optional[Path]
    tables: Dict[str, Path]


def cache_dir() -> Path:
    return install.whisperjav_cache_root() / "quality-zh"


def check_gpu(device=None) -> None:
    """Raises CrispASRSetupError when CrispASR is not there or would run on the processor."""
    runtime = install.runtime_status(device)
    if not runtime.use_gpu:
        raise CrispASRSetupError(NO_GPU_TEXT.format(reason=runtime.reason))


def llama_server(log: Log) -> Path:
    own = os.environ.get(LLAMA_SERVER_ENV, "").strip()
    if own:
        if not Path(own).is_file():
            raise CrispASRSetupError(f"{LLAMA_SERVER_ENV} names a file that is not there: {own}")
        return Path(own)
    if sys.platform != "win32" or install.platform.machine().lower() not in ("amd64", "x86_64"):
        found = shutil.which("llama-server")
        if not found:
            raise CrispASRSetupError(NO_SERVER_TEXT)
        return Path(found)
    folder = cache_dir() / f"llama-{LLAMA_VERSION}"
    if not folder.exists():
        log(f"First use: downloading llama.cpp {LLAMA_VERSION} (31 MB, once), which runs the translation model")
        folder.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
            archive = fetch(LLAMA_URL, LLAMA_SHA256, Path(temp) / "llama.zip")
            with zipfile.ZipFile(archive) as z:
                z.extractall(Path(temp) / "llama")
            os.replace(Path(temp) / "llama", folder)  # the folder appears whole or not at all
    return folder / "llama-server.exe"


def conversion_tables() -> Dict[str, Path]:
    out = {}
    for name, sha256 in OPENCC_TABLES.items():
        out[name] = cache_dir() / f"{name}-{sha256[:12]}.txt"
        if not out[name].exists():
            fetch(f"{OPENCC}/{name}.txt", sha256, out[name])
    return out


def prepare(temp_dir: Path, log: Log, languages: Sequence[str]) -> Files:
    """Every file the run needs, small ones first, so that a run that cannot work stops before the big downloads."""
    chinese = any(language != "ja" for language in languages)
    server = llama_server(log) if chinese else None
    tables = conversion_tables() if "zh-hant" in languages else {}
    needed = MODELS if chinese else (WHISPER, QWEN)
    missing = [m for m in needed if not install.model_status(m).downloaded]
    if missing:
        log(f"First use: {sum(m.size for m in missing) / 1e9:.1f} GB of models are downloaded, once: "
            + "; ".join(f"{m.label}, licence: {m.licence}" for m in missing))
    paths = {m: install.stage_model(install.ensure_model(m), temp_dir, m.sha256, keep_name=True) for m in needed}
    return Files(paths[WHISPER], paths[QWEN], paths.get(SAKURA), server, tables)
