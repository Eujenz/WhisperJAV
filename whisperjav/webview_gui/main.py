import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Dict, List, Optional

import webview
from webview.dom import DOMEventHandler

from whisperjav import __version__
from whisperjav.app import DEFAULT_LANGUAGES, EVENT, LANGUAGES, MEDIA, QUALITY, find_films
from whisperjav.log import cache_root
from whisperjav.quality_zh.server import end_with_this_process

TITLE = "WhisperJAV Lite"
ASSETS = Path(__file__).parent / "assets"
DEFAULTS = {"mode": QUALITY, "languages": DEFAULT_LANGUAGES.split(","), "output_dir": "", "overwrite": False}


def settings_file() -> Path:
    return cache_root() / "gui.json"


def valid(settings: Dict) -> Dict:
    """The known settings, each with a value the run accepts."""
    out = {name: settings[name] if isinstance(settings.get(name), type(value)) else value
           for name, value in DEFAULTS.items()}
    if out["mode"] not in LANGUAGES:
        out["mode"] = QUALITY
    out["languages"] = [code for code in LANGUAGES[out["mode"]] if code in out["languages"]] or ["zh-hant"]
    return out


def command(settings: Dict) -> List[str]:
    settings = valid(settings)
    out = [sys.executable.replace("pythonw.exe", "python.exe"), "-X", "utf8", "-m", "whisperjav", "--events",
           "--mode", settings["mode"], "--languages", ",".join(settings["languages"])]
    if settings["output_dir"]:
        out += ["--output-dir", settings["output_dir"]]
    if settings["overwrite"]:
        out.append("--overwrite")
    return out + ["-"]  # the films come through stdin


class Api:
    """What the page can call. Names that start with _ are not offered to it."""

    def __init__(self):
        self._window = None
        self._process: Optional[subprocess.Popen] = None
        self._events: List[Dict] = []
        self._lock = threading.Lock()

    # --- films
    def expand(self, paths: List[str]) -> List[Dict]:
        """The films among dropped or chosen files and folders."""
        return [{"path": str(film.path), "name": film.path.name, "folder": str(film.path.parent),
                 "root": str(film.root) if film.root else None}
                for film in find_films(paths)]

    def choose_files(self) -> List[Dict]:
        kinds = "影片與音訊 (" + ";".join("*" + ending for ending in sorted(MEDIA)) + ")"
        return self.expand(self._window.create_file_dialog(webview.FileDialog.OPEN, allow_multiple=True,
                                                           file_types=(kinds,)) or [])

    def choose_folder(self) -> List[Dict]:
        return self.expand(self._window.create_file_dialog(webview.FileDialog.FOLDER) or [])

    def choose_output(self) -> str:
        chosen = self._window.create_file_dialog(webview.FileDialog.FOLDER)
        return chosen[0] if chosen else ""

    def show_file(self, path: str) -> None:
        """A finished subtitle file, or a film, in the file manager."""
        if sys.platform == "win32" and Path(path).exists():
            subprocess.Popen(f'explorer /select,"{Path(path)}"')

    # --- settings
    def state(self) -> Dict:
        try:
            saved = json.loads(settings_file().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved = {}
        return {"version": __version__, "settings": valid(saved if isinstance(saved, dict) else {}),
                "choices": {mode: list(codes) for mode, codes in LANGUAGES.items()}, "running": self._running()}

    def save(self, settings: Dict) -> None:
        settings_file().parent.mkdir(parents=True, exist_ok=True)
        settings_file().write_text(json.dumps(valid(settings), ensure_ascii=False, indent=1), encoding="utf-8")

    # --- the run
    def _running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def start(self, films: List[Dict], settings: Dict) -> bool:
        with self._lock:
            if self._running() or not films:
                return False
            self.save(settings)
            package_root = str(Path(__file__).resolve().parents[2])
            self._events = []
            self._process = subprocess.Popen(
                command(settings), cwd=package_root, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self._job = end_with_this_process(self._process)
            with self._process.stdin as out:
                json.dump([[film["path"], film.get("root")] for film in films], out)
        threading.Thread(target=self._read, args=(self._process, self._events), daemon=True).start()
        return True

    @staticmethod
    def _read(process: subprocess.Popen, events: List[Dict]) -> None:
        for line in process.stdout:
            text, mark, event = line.rstrip("\n").partition(EVENT + "{")
            if text.strip():
                events.append({"event": "log", "text": text, "level": "INFO"})
            if mark:
                try:
                    events.append(json.loads("{" + event))
                except ValueError:
                    events.append({"event": "log", "text": line.strip(), "level": "INFO"})
        events.append({"event": "end", "status": process.wait()})

    def events(self, since: int) -> List[Dict]:
        return self._events[since:]

    def stop(self) -> None:
        """Ends the run at once. The film in work has no file yet; finished films keep theirs."""
        if self._running():
            self._process.kill()  # the translation server ends with it


def _on_drop(window, event) -> None:
    files = event.get("dataTransfer", {}).get("files", [])
    paths = [file["pywebviewFullPath"] for file in files if file.get("pywebviewFullPath")]
    if paths:
        window.evaluate_js(f"dropped({json.dumps(paths)})")


def _may_close(api: Api) -> bool:
    if not api._running() or sys.platform != "win32":
        return True
    import ctypes

    text = "字幕還沒做完。關閉視窗會停止工作，已完成的字幕會保留。\n\n要關閉嗎？"
    return ctypes.windll.user32.MessageBoxW(None, text, TITLE, 0x4 | 0x30 | 0x40000) == 6  # Yes/No, warning, on top


def main() -> None:
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("WhisperJAV.Lite")  # its own taskbar icon
    api = Api()
    window = api._window = webview.create_window(TITLE, str(ASSETS / "index.html"), js_api=api, width=980, height=800,
                                                 min_size=(720, 600), text_select=True)

    def loaded() -> None:
        window.dom.document.events.drop += DOMEventHandler(lambda event: _on_drop(window, event), True, True)

    window.events.loaded += loaded
    window.events.closing += lambda: _may_close(api)
    webview.start(private_mode=True, icon=str(ASSETS / "WhisperJAV.ico"),
                  debug=bool(os.environ.get("WHISPERJAV_DEBUG")))
    api.stop()


if __name__ == "__main__":
    main()
