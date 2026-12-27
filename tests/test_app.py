"""The run (whisperjav/app.py) and the window's side of it, without a model."""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from whisperjav import app
from whisperjav.crispasr import install
from whisperjav.crispasr.errors import CrispASRSetupError
from whisperjav.lite.subtitles import Line
from whisperjav.log import logger

REPO = Path(__file__).resolve().parent.parent


class Transcriber:
    def __init__(self, languages):
        self.languages = languages

    def transcribe(self, audio):
        if audio is None:
            raise RuntimeError("no sound")
        return [Line(0.5, 1.5, "はい")]

    def translate(self, lines):
        return {code: [Line(0.5, 1.5, code)] for code in self.languages}


@pytest.fixture
def films(tmp_path, monkeypatch):
    """Two films as they are downloaded, with other files beside them."""
    monkeypatch.setattr(app, "make_transcriber", lambda mode, languages, model: Transcriber(languages))
    monkeypatch.setattr("whisperjav.lite.run.read_audio", lambda p: None if "bad" in p.name else np.zeros(9, np.int16))
    for name in ("in/a/one.mp4", "in/a/投稿送邀请码.txt", "in/two.MKV", "in/cover.jpg", "in/two.mkv.part"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    return tmp_path / "in"


def names(folder):
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


def test_films_are_found_once_and_nothing_else(films):
    found = app.find_films([str(films), str(films / "two.MKV"), str(films / "cover.jpg"), str(films / "gone.mp4")])
    assert [film.path.name for film in found] == ["one.mp4", "two.MKV"]


def test_only_subtitle_files_are_written(films):
    before, events = names(films), []
    assert app.run(app.find_films([str(films)]), "lite", ["zh-hant", "ja"], report=events.append) == 0
    assert set(names(films)) - set(before) == {
        "a/one.zh-hant.whisperjav.srt", "a/one.ja.whisperjav.srt", "two.zh-hant.whisperjav.srt", "two.ja.whisperjav.srt"}
    assert not [p for p in films.rglob("*") if p.is_dir() and p.name != "a"]
    assert [e["state"] for e in events] == ["working", "done", "working", "done"]
    assert events[1]["lines"] == 1 and events[1]["files"][0].endswith("one.zh-hant.whisperjav.srt")


def test_the_chosen_folder_keeps_the_subfolders(films, tmp_path):
    app.run(app.find_films([str(films)]), "lite", ["ja"], tmp_path / "out")
    assert names(tmp_path / "out") == ["a/one.ja.whisperjav.srt", "two.ja.whisperjav.srt"]


def test_a_subtitle_that_is_there_is_never_changed_unasked(films):
    mine = films / "two.ja.whisperjav.srt"
    mine.write_text("mine", encoding="utf-8")
    film, events = app.find_films([str(films / "two.MKV")]), []
    assert app.run(film, "lite", ["zh-hant", "ja"]) == 0
    assert mine.read_text(encoding="utf-8") == "mine" and (films / "two.zh-hant.whisperjav.srt").exists()
    app.run(film, "lite", ["zh-hant", "ja"], report=events.append)
    assert [e["state"] for e in events] == ["skipped"]
    app.run(film, "lite", ["zh-hant", "ja"], overwrite=True)
    assert mine.read_text(encoding="utf-8") != "mine"


def test_one_bad_film_does_not_stop_the_others(films):
    (films / "a" / "bad.mp4").write_bytes(b"")
    (films / "two.avi").write_bytes(b"")  # would write two.MKV's files
    events = []
    assert app.run(app.find_films([str(films)]), "lite", ["ja"], report=events.append) == 1
    assert {Path(e["path"]).name: e["state"] for e in events} == {
        "bad.mp4": "failed", "one.mp4": "done", "two.avi": "done", "two.MKV": "failed"}


def test_a_pc_that_cannot_do_it_stops_at_once(films, monkeypatch):
    def refuse(*_a):
        raise CrispASRSetupError("no GPU")

    monkeypatch.setattr(app, "make_transcriber", refuse)
    events = []
    assert app.run(app.find_films([str(films)]), "quality-zh", ["ja"], report=events.append) == 2
    assert [e["state"] for e in events] == ["working", "failed"]


def test_languages_are_checked_for_the_mode(capsys):
    with pytest.raises(SystemExit):
        app.main(["a.mp4", "--languages", "en"])
    assert "quality-zh does not write en" in capsys.readouterr().err


def test_events_tell_the_stage(capsys):
    handler = app._Events()
    logger.addHandler(handler)
    try:
        logger.error("Whisper large-v2: 40%")
    finally:
        logger.removeHandler(handler)
    first, second = [json.loads(line.removeprefix(app.EVENT)) for line in capsys.readouterr().out.splitlines()]
    assert first == {"event": "stage", "stage": "Whisper large-v2", "percent": 40} and second["event"] == "log"


def test_the_program_starts_without_pytorch():
    code = ("import sys, whisperjav.app, whisperjav.lite.run, whisperjav.quality_zh.run;"
            "print([x for x in ('torch', 'transformers', 'huggingface_hub') if x in sys.modules])")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO, timeout=60)
    assert done.stdout.strip() == "[]", done.stderr


# ---------------------------------------------------------------- model files
def test_a_damaged_download_is_fetched_again_and_a_good_one_checked_once(tmp_path, monkeypatch):
    import hashlib

    monkeypatch.setattr(install, "cache_root", lambda: tmp_path / "cache")
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(name, raising=False)
    model = install.ModelFile("m", "M", "whisper", "r/m", "m.bin", "0" * 40, 4, hashlib.sha256(b"good").hexdigest(), "MIT")
    path, forced = tmp_path / "m.bin", []

    def download(_model, force=False):
        forced.append(force)
        path.write_bytes(b"good" if force else b"evil")
        return path

    pytest.importorskip("huggingface_hub")
    monkeypatch.setattr(install, "_hf_download", download)
    monkeypatch.setattr(install, "find_model", lambda _m: (path if path.exists() else None, False))
    assert install.ensure_model(model) == path and forced == [False, True]
    monkeypatch.setattr(install, "_sha256_of", lambda _p: pytest.fail("checked twice"))
    assert install.ensure_model(model) == path


# ---------------------------------------------------------------- the window
@pytest.fixture
def gui(tmp_path, monkeypatch):
    pytest.importorskip("webview")
    from whisperjav.webview_gui import main

    monkeypatch.setattr(main, "settings_file", lambda: tmp_path / "gui.json")
    return main


def test_settings_are_kept_and_made_valid(gui):
    api = gui.Api()
    assert api.state()["settings"] == gui.DEFAULTS
    api.save({"mode": "quality-zh", "languages": ["ja", "en"], "output_dir": "D:/字幕", "overwrite": True, "x": 1})
    assert api.state()["settings"] == {"mode": "quality-zh", "languages": ["ja"], "output_dir": "D:/字幕", "overwrite": True}
    gui.settings_file().write_text('{"mode": "balanced", "languages": 3}', encoding="utf-8")
    assert api.state()["settings"] == gui.DEFAULTS


def test_every_choice_in_the_window_is_one_the_run_takes(gui):
    page = (gui.ASSETS / "index.html").read_text(encoding="utf-8")
    for mode, codes in app.LANGUAGES.items():
        assert f'name="mode" value="{mode}"' in page
        for code in codes:
            assert f'name="language" value="{code}"' in page
            assert gui.command({"mode": mode, "languages": [code]})[-3:] == ["--languages", code, "-"]


def test_the_window_gets_the_run_s_events(gui, monkeypatch):
    code = ("import json,sys; f=json.load(sys.stdin); print('noise@@'+json.dumps({'event':'film','path':f[0][0]}),flush=True);"
            "import time; time.sleep(60 if f[0][1] else 0)")
    monkeypatch.setattr(gui, "command", lambda settings: [sys.executable, "-X", "utf8", "-c", code])
    api = gui.Api()

    def until_end():
        for _ in range(200):
            if api.events(0) and api.events(0)[-1]["event"] == "end":
                return api.events(0)
            time.sleep(0.05)
        pytest.fail("no end")

    assert api.start([{"path": "影片.mp4", "root": None}], {})
    events = until_end()
    assert events[0]["text"] == "noise" and events[1]["path"] == "影片.mp4" and events[-1]["status"] == 0
    assert api.start([{"path": "b.mp4", "root": "x"}], {}) and not api.start([{"path": "c.mp4"}], {})
    api.stop()
    assert until_end()[-1]["status"] != 0
