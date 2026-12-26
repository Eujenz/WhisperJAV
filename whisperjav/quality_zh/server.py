"""llama.cpp's llama-server: started on a free local port for one translation, and always gone afterwards."""

import json
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List

START_S = 300   # the longest wait for the model to load: 8 GB from a slow disk
ANSWER_S = 600  # and for one answer
CONTEXT = 4096
MAX_TOKENS = 500


class TranslationServerError(RuntimeError):
    """llama-server did not start, or stopped."""


def _end_with_this_process(process: subprocess.Popen):
    """Windows: put ``process`` in a job that ends with this program, however it ends. The GUI's Stop button ends
    WhisperJAV at once, with no clean-up, and a server left behind would keep 9 GB of memory."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("Basic", Basic), ("IoInfo", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    job, limits = kernel.CreateJobObjectW(None, None), Extended()
    limits.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
    kernel.AssignProcessToJobObject(job, int(process._handle))
    return job  # Windows closes it with this program


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TranslationServer:
    """``with TranslationServer(...) as chat: chat(messages)`` gives the model's answer."""

    def __init__(self, program: Path, model: Path, log_file: Path):
        self._program, self._model, self._log_file = Path(program), Path(model), Path(log_file)
        self._process = None

    def __enter__(self) -> "TranslationServer":
        port = _free_port()
        self._url = f"http://127.0.0.1:{port}"
        # No -ngl: llama.cpp itself puts as much of the model on the GPU as fits
        command = [str(self._program), "-m", str(self._model), "-c", str(CONTEXT), "-np", "1", "--no-webui",
                   "--host", "127.0.0.1", "--port", str(port)]
        self._log_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self._log_file, "wb") as out:
            self._process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self._job = _end_with_this_process(self._process)
        try:
            self._wait()
        except BaseException:
            self.__exit__()
            raise
        return self

    def _wait(self) -> None:
        deadline = time.monotonic() + START_S
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                raise TranslationServerError(f"The translation model could not be loaded: {self._last_words()}")
            try:
                with urllib.request.urlopen(f"{self._url}/health", timeout=5):
                    return
            except OSError:  # not listening yet, or "loading model" (503)
                time.sleep(0.3)
        raise TranslationServerError(f"The translation model was not ready after {START_S} seconds")

    def _last_words(self) -> str:
        lines = self._log_file.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        return " / ".join(lines[-3:]) or f"exit status {self._process.returncode}"

    def __call__(self, messages: List[Dict[str, str]]) -> str:
        body = {"messages": messages, "temperature": 0, "max_tokens": MAX_TOKENS,
                "chat_template_kwargs": {"enable_thinking": False}}
        request = urllib.request.Request(f"{self._url}/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=ANSWER_S) as response:
                answer = json.load(response)["choices"][0]["message"]["content"] or ""
        except urllib.error.HTTPError as e:
            raise TranslationServerError(f"The translation server refused a request: {e.read()[:300]!r}") from e
        except OSError as e:
            raise TranslationServerError(f"The translation server stopped: {e}; {self._last_words()}") from e
        return re.sub(r"<think>.*?</think>", "", answer, flags=re.S).strip()

    def __exit__(self, *_exc) -> None:
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(10)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
