"""Whether CrispASR can run here, and its model files.

Each file is downloaded by repository, name and pinned commit into the Hugging Face cache. Its SHA-256 is checked once
and remembered by size and modification time. CrispASR cannot open a model path with Japanese or Chinese characters on
Windows, so such a file is staged under a plain-ASCII name (``stage_model``).
"""

import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import List, Optional, Tuple

from whisperjav.crispasr.errors import CrispASRSetupError
from whisperjav.crispasr.manifest import ModelFile
from whisperjav.log import cache_root, logger

MODEL_DIR_ENV = "WHISPERJAV_CRISPASR_MODEL_DIR"  # a folder filled by hand
STAGE_FOLDER = "crispasr_stage"
MIRROR = "https://hf-mirror.com"
_MB = 1_000_000
_MODEL_SPACE_FACTOR = 1.1  # the file size plus 10%

NO_STAGE_TEXT = ("CrispASR cannot open the model's folder (its name has non-ASCII characters) and no "
                 "plain-named folder was found for a link or copy. Put {filename} in a plain-named "
                 "folder and set " + MODEL_DIR_ENV + " to it.")


def mb(n_bytes: int) -> str:
    return f"{n_bytes / _MB:,.0f} MB"


def hub_offline() -> bool:
    return any(os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")
               for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"))


def _verified_models_record() -> Path:
    return cache_root() / "crispasr" / "verified-models.json"


def _check_free_space(folder: Path, needed: int, what: str) -> None:
    folder = Path(folder)
    probe = folder
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        free = shutil.disk_usage(probe).free
    except OSError:
        return  # cannot tell; the copy or download itself will fail clearly if the disk fills
    if free < needed:
        raise CrispASRSetupError(
            f"Not enough disk space for {what}: {mb(needed)} needed in {probe}, {mb(free)} free.")


def _sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _lacks_avx2() -> bool:
    """CrispASR's Windows libraries need AVX2. An old Windows that cannot tell counts as having it."""
    if sys.platform != "win32" or platform.machine().lower() not in ("amd64", "x86_64") or sys.getwindowsversion().build < 19041:
        return False
    import ctypes

    return not ctypes.windll.kernel32.IsProcessorFeaturePresent(40)  # PF_AVX2_INSTRUCTIONS_AVAILABLE


def why_no_gpu() -> Optional[str]:
    """Why CrispASR cannot use a GPU here, or None when it can. Its libraries are not loaded for this."""
    try:
        version = importlib.metadata.version("crispasr")
    except importlib.metadata.PackageNotFoundError:
        return "CrispASR is not installed"
    if not version.partition("+")[2].lower().startswith(("vulkan", "cuda")):
        return f"CrispASR {version} is the build for the processor only"
    return "the processor lacks AVX2" if _lacks_avx2() else None


def find_model(model: ModelFile) -> Tuple[Optional[Path], bool]:
    """The model file on this PC, or None; and whether it is in the user's own folder. No network."""
    folder = os.environ.get(MODEL_DIR_ENV, "").strip()
    if folder:
        path = Path(folder) / model.filename
        if path.is_file() and path.stat().st_size == model.size:
            return path, True
    from huggingface_hub import try_to_load_from_cache

    hit = try_to_load_from_cache(model.repo_id, model.filename, revision=model.revision)
    if isinstance(hit, str) and Path(hit).is_file() and Path(hit).stat().st_size == model.size:
        return Path(hit), False
    return None, False


def _load_verified() -> dict:
    try:
        return json.loads(_verified_models_record().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _remember_verified(path: Path, sha256: str) -> None:
    record = _load_verified()
    st = Path(path).stat()
    record[os.path.realpath(path)] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": sha256}
    target = _verified_models_record()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(record, indent=1), encoding="utf-8")
    except OSError as e:
        logger.debug(f"CrispASR: could not record the model check ({e})")


def _already_verified(path: Path, sha256: str) -> bool:
    entry = _load_verified().get(os.path.realpath(path))
    if not entry:
        return False
    st = Path(path).stat()
    return (entry.get("sha256") == sha256 and entry.get("size") == st.st_size
            and entry.get("mtime_ns") == st.st_mtime_ns)


def _hf_download(model: ModelFile, force: bool = False) -> Path:
    from huggingface_hub import hf_hub_download

    def fetch(**where) -> Path:
        return Path(hf_hub_download(model.repo_id, model.filename, revision=model.revision, force_download=force,
                                    **where))

    logger.info(f"Downloading the model {model.label} ({mb(model.size)}) from {model.repo_id}")
    try:
        return fetch()
    except Exception as e:
        logger.warning(f"The download failed ({e}); trying {MIRROR}")
        try:
            return fetch(endpoint=MIRROR)  # its SHA-256 is checked like any other
        except Exception:
            raise CrispASRSetupError(f"Downloading the model {model.label} failed: {e}") from e


def ensure_model(model: ModelFile) -> Path:
    """The model file on this PC, downloading it if needed, with its SHA-256 checked once.

    A damaged file in the cache is deleted and downloaded once more; a damaged file in the user's own
    folder is reported and never deleted.
    """
    offline = hub_offline()
    path, own_folder = find_model(model)
    if path is None:
        if offline:
            raise CrispASRSetupError(f"The model {model.label} ({model.filename}, {mb(model.size)}) is not "
                                     f"downloaded yet, and offline mode allows no download.")
        from huggingface_hub import constants

        _check_free_space(Path(constants.HF_HUB_CACHE), int(model.size * _MODEL_SPACE_FACTOR), f"the model {model.label}")
        path = _hf_download(model)
    if _already_verified(path, model.sha256):
        return path

    logger.info(f"Checking the model file {model.filename} ({mb(model.size)})")
    if _sha256_of(path) == model.sha256:
        _remember_verified(path, model.sha256)
        return path
    if own_folder:
        raise CrispASRSetupError(f"The model file {path} (from {MODEL_DIR_ENV}) is damaged: its SHA-256 "
                                 f"does not match {model.repo_id} at the pinned revision.")
    if offline:
        raise CrispASRSetupError(f"The model file {path} is damaged, and offline mode allows no new download.")
    logger.warning(f"The model file {path} is damaged; downloading it again")
    real = Path(os.path.realpath(path))
    for p in {path, real}:
        try:
            p.unlink()
        except OSError:
            pass
    path = _hf_download(model, force=True)
    if _sha256_of(path) != model.sha256:
        raise CrispASRSetupError(f"The model {model.label} was damaged twice; it cannot be used.")
    _remember_verified(path, model.sha256)
    return path


def stage_candidates(temp_dir: Path) -> List[Tuple[Path, bool]]:
    """Folders a staged model may go in, in order, each with whether a copy there outlives the run:
    %PUBLIC%\\WhisperJAV\\crispasr and %ProgramData%\\WhisperJAV\\crispasr on Windows, then
    <temp>\\crispasr_stage. Only folders whose own path is all ASCII."""
    out: List[Tuple[Path, bool]] = []
    if sys.platform == "win32":
        for env in ("PUBLIC", "ProgramData"):
            base = os.environ.get(env, "").strip()
            if base:
                out.append((Path(base) / "WhisperJAV" / "crispasr", True))
    out.append((Path(temp_dir) / STAGE_FOLDER, False))
    return [(folder, keeps) for folder, keeps in out if str(folder.resolve()).isascii()]


def _same_file(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def stage_model(model_path: Path, temp_dir: Path, sha256: str) -> Path:
    """The model's path as CrispASR can open it: itself when all ASCII, else a plain-ASCII name.

    A hard link (no extra disk) is tried in every candidate folder; only if none can be made is a copy made, in the
    first candidate with room. The staged file is in a folder named after the model's SHA-256. A link is reused only if
    it is the same file as the model; a copy only if its own check is on record. The file the path leads to is staged:
    the Hugging Face cache holds its files as symbolic links with Windows Developer Mode on.
    Raises CrispASRSetupError when neither works.
    """
    model_path = Path(model_path).absolute()
    if str(model_path).isascii():
        return model_path
    real = Path(os.path.realpath(model_path))
    name = Path(sha256[:16]) / model_path.name
    candidates = stage_candidates(temp_dir)
    usable: List[Tuple[Path, bool]] = []
    for folder, keeps in candidates:
        try:
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            continue
        usable.append((folder, keeps))
        dst = folder / name
        if _same_file(dst, real):
            return dst
        if dst.is_file() and _already_verified(dst, sha256):
            return dst  # a copy made by an earlier run, checked when it was made
    for folder, _keeps in usable:
        dst = folder / name
        try:
            if os.path.lexists(dst):  # a stale link or a copy without a check record: replace it
                os.unlink(dst)
            os.link(real, dst)
        except OSError:
            continue
        logger.info(f"The model was linked to {folder}, because CrispASR cannot open its folder's name")
        return dst
    size = real.stat().st_size
    for folder, _keeps in usable:
        dst = folder / name
        part = dst.with_name(dst.name + ".part")
        try:
            _check_free_space(folder, int(size * _MODEL_SPACE_FACTOR), "a copy of the model")
            shutil.copy2(real, part)
            os.replace(part, dst)
        except (OSError, CrispASRSetupError) as e:
            logger.debug(f"CrispASR: no copy of the model in {folder} ({e})")
            try:
                part.unlink()
            except OSError:
                pass
            continue
        _remember_verified(dst, sha256)
        logger.info(f"The model was copied to {folder} ({mb(size)}), because CrispASR cannot open its folder's name")
        return dst
    raise CrispASRSetupError(NO_STAGE_TEXT.format(filename=model_path.name))
