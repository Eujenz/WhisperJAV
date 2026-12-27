"""CrispASR's own messages: warnings and errors go to the run's log, the hundreds of start-up details nowhere."""

import ctypes
from pathlib import Path

from whisperjav.log import logger

# ggml's log levels (ggml.h, enum ggml_log_level). CONT continues the message before it.
_INFO, _CONT = 2, 5
_CALLBACK = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)
_handler = None  # kept here: the library holds only a pointer
_last_shown = False
ALWAYS_SHOWN = ("no GPU found", "DECODER FAILED")


def _handle(level, text, _user_data) -> None:
    global _last_shown
    try:
        message = (text or b"").decode("utf-8", "replace")
        if level != _CONT:
            _last_shown = level > _INFO or any(part in message for part in ALWAYS_SHOWN)
        if _last_shown and message.strip():
            logger.warning(f"CrispASR: {message.strip()}")
    except Exception:
        pass  # a log line must never break a run


def quiet_debug_lines(crispasr_module) -> None:
    """Register the handler, once. whisper_log_set of the binding's own library sets whisper.cpp's logger and ggml's."""
    global _handler
    if _handler is not None:
        return
    try:
        set_log = ctypes.CDLL(str(Path(crispasr_module._binding._find_lib()))).whisper_log_set
    except (OSError, AttributeError, TypeError) as e:
        logger.debug(f"CrispASR's log could not be reached: {e}")
        return
    set_log.argtypes, set_log.restype = [_CALLBACK, ctypes.c_void_p], None
    _handler = _CALLBACK(_handle)
    set_log(_handler, None)
