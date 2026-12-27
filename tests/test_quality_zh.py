"""--mode quality-zh (whisperjav/quality_zh), without downloading a model or using a GPU."""

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from whisperjav.crispasr.errors import CrispASRSetupError
from whisperjav.lite import lite_mode_requested
from whisperjav.lite.subtitles import Line
from whisperjav.quality_zh import models, server, speech
from whisperjav.quality_zh.fuse import fuse, without_labels
from whisperjav.quality_zh.run import DEFAULT_LANGUAGES, QualityTranscriber, parse_languages
from whisperjav.quality_zh.translate import PROMPT, chunks, on_screen, translate
from whisperjav.quality_zh.wording import TraditionalChinese, readings, subtitle_marks, worth_translating


REPO = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- times
def test_speech_is_grouped_and_times_come_back():
    spans = [(10.0, 20.0), (25.0, 60.0), (62.0, 80.0), (200.0, 201.0)]
    groups = speech.group_spans(spans)
    assert groups == [[(10.0, 20.0), (25.0, 60.0)], [(62.0, 80.0)], [(200.0, 201.0)]]
    assert speech.in_film_time(2, 4, groups[0]) == (12.0, 14.0)
    assert speech.in_film_time(12, 14, groups[0]) == (27.0, 29.0)
    assert speech.in_film_time(9.8, 12, groups[0]) == (25.0, 27.0)      # a little early: the next piece's line
    assert speech.in_film_time(5, 11, [(10.0, 20.0), (100.0, 110.0)]) == (15.0, 20.3)  # not through the silence


def test_the_second_listen_is_where_only_the_small_model_heard_a_sentence():
    small = [Line(5, 6, "今日は寒いですね"), Line(20, 21, "明日も来ますか"), Line(21.5, 22, "お願いします"),
             Line(40, 41, "ああっ")]
    assert speech.unheard_spans([Line(5, 6, "今日は寒いね")], small) == [(19.4, 22.6)]
    assert speech.sentence_spans(small) == [(5, 6), (20, 21), (21.5, 22)]


def test_half_a_character_does_not_lose_the_piece():
    class Library:
        whisper_full_n_segments = staticmethod(lambda c: 2)
        whisper_full_get_segment_t0 = staticmethod(lambda c, i: i * 100)
        whisper_full_get_segment_t1 = staticmethod(lambda c, i: i * 100 + 50)
        whisper_full_get_segment_text = staticmethod(lambda c, i: ["雨だ".encode() + b"\xe3\x81", b"\xe3"][i])

    class Model:
        _lib, _ctx = Library, 1

        def transcribe_pcm(self, *_a, **_k):
            b"\xe3".decode()

    listener = speech.WhisperListener.__new__(speech.WhisperListener)
    listener._model = Model()
    assert listener._hear(np.zeros(16000, np.float32)) == [Line(0, 0.5, "雨だ")]


# ---------------------------------------------------------------- three transcripts to one
def test_the_helper_is_used_only_where_the_small_model_agrees():
    base = [Line(0, 2, "昨日の映画は面白かった"), Line(10, 12, "駅前で大木さん"), Line(30, 31, "ご視聴ありがとうございました")]
    helper = [Line(0, 2, "昨日の英語は面白かった"), Line(10, 12, "駅前で待ってます"), Line(20, 22, "傘を忘れないで"),
              Line(50, 52, "これは誰も言っていない"), Line(15, 17, "昨日の映画は面白かったよ")]
    small = [Line(0, 2, "昨日の映画は面白かった"), Line(10, 12, "駅前で待ってます"), Line(15, 17, "昨日の映画は面白かった"),
             Line(20, 22, "傘忘れないで")]
    assert [line.text for line in fuse(base, helper, small)] == [
        "昨日の映画は面白かった", "駅前で待ってます", "傘を忘れないで"]


@pytest.mark.parametrize("text, expected", [
    ("(娘)うん、好き", "うん、好き"),
    ("（スタッフ） 大丈夫、大丈夫。", "大丈夫、大丈夫。"),
    ("(お母さん)どうぞ。 (娘)ありがとう。", "どうぞ。 ありがとう。"),
    ("お母さん「あ、うん」", "あ、うん"),
    ("(娘)「はい、行きます」", "はい、行きます"),
    ("父)寒いね。娘)うん", "寒いね。 うん"),
    ("娘:おやつはないよ!", "おやつはないよ!"),
    ("(笑)", ""),
    # said, not labels
    ("お母さん、「はい」って言って", "お母さん、「はい」って言って"),
    ("「奥さん」って呼ばれてた", "「奥さん」って呼ばれてた"),
    ("娘が「うん」と言った", "娘が「うん」と言った"),
    ("10:30に駅で", "10:30に駅で"),
    ("お母さんは元気?", "お母さんは元気?"),
])
def test_guessed_speakers_are_taken_out(text, expected):
    assert without_labels(text) == expected


def test_a_line_keeps_its_words_when_its_speaker_goes():
    base = [Line(0, 2, "(娘)傘を忘れないで"), Line(5, 6, "(笑)"), Line(8, 10, "母「駅で待ってます」")]
    assert [line.text for line in fuse(base, [], [])] == ["傘を忘れないで", "駅で待ってます"]


def test_fused_lines_do_not_overlap():
    lines = fuse([Line(0, 5, "おはようございます"), Line(4.9, 6, "コーヒーにしますか")], [], [])
    assert [(x.start, round(x.end, 2)) for x in lines] == [(0, 4.88), (4.9, 6)]


# ---------------------------------------------------------------- wording
@pytest.mark.parametrize("text, expected", [
    ("家に行く", "家に行く"), ("駅まで行くよ", "駅まで行くよ"), ("一緒に行こう", "一緒に行こう"), ("もう行く", "もうイく"),
    ("もういく。", "もうイく。"), ("いくぞ", "始めるぞ"), ("いくつですか", "いくつですか")])
def test_readings(text, expected):
    assert readings(text) == expected


def test_moans_and_repeats():
    lines = [Line(0, 1, "あっ、ああ"), Line(1, 2, "はい"), Line(2, 3, "だめだめだめだめだめ"), Line(3, 4, "…そうですね…")]
    assert [x.text for x in worth_translating(lines)] == ["はい", "だめだめ", "そうですね"]


def test_traditional_chinese(tmp_path):
    rows = {"STCharacters": "后\t後 后\n发\t發 髮\n台\t臺 台\n里\t裏 里", "STPhrases": "皇后\t皇后\n头发\t頭髮",
            "TWVariants": "裏\t裡"}
    for name, text in rows.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    convert = TraditionalChinese({name: tmp_path / name for name in rows})
    assert convert("皇后后台里发头发") == "皇后後台裡發頭髮"
    assert subtitle_marks("“真的?”好,走吧。") == "「真的？」好，走吧"


# ---------------------------------------------------------------- translation
def _lines(n, step=2.0):
    return [Line(i * step, i * step + 1, f"台詞その{i}") for i in range(n)]


def test_chunks():
    assert [len(c) for c in chunks(_lines(23))] == [10, 10, 3]
    assert [len(c) for c in chunks([Line(0, 1, "a"), Line(50, 51, "b")])] == [1, 1]


def test_the_lines_before_go_along_until_the_scene_changes():
    asked = []

    def chat(messages):
        asked.append(messages)
        return "\n".join(f"译{x}" for x in range(len(messages[-1]["content"].removeprefix(PROMPT).split("\n"))))

    lines = _lines(12) + [Line(500, 501, "新しい場面")]
    assert len(translate(lines, chat)) == 13
    assert [len(m) for m in asked] == [1, 3, 1]
    assert asked[1][0]["content"].split("\n")[0] == "台詞その0" and asked[1][1]["content"].startswith("译0\n译1")


def test_a_lost_line_break_is_asked_line_by_line_and_japanese_left_over_again():
    def chat(messages):
        text = messages[-1]["content"].removeprefix(PROMPT)
        if "\n" in text:
            return "只有一行"
        return "第零" if text.endswith("0") else "まだ日本語"

    assert translate(_lines(3), chat) == ["第零", "", ""]
    # with context the answer is wrong, without it right
    warm = _lines(10) + [Line(21, 22, "台詞その1")]
    answers = iter(["\n".join(["好"] * 10), "まだ日本語", "好了"])
    assert translate(warm, lambda _m: next(answers))[-1] == "好了"


def test_subtitles_can_be_read_and_never_overlap():
    lines = [Line(0, 0.2, ""), Line(1, 1.3, ""), Line(1.8, 2, ""), Line(9, 30, ""), Line(40, 41, ""), Line(41.2, 42, "")]
    out = on_screen(lines, ["好", "", "等一下我马上过去", "走", "可以", "可以"])
    assert [(x.start, round(x.end, 2), x.text) for x in out] == [
        (0, 1.0, "好"), (1.8, 3.08, "等一下我马上过去"), (9, 17, "走"), (40, 42.2, "可以")]


# ---------------------------------------------------------------- the server
FAKE = r"""
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
class H(BaseHTTPRequestHandler):
    def _send(self, body):
        self.send_response(200); self.end_headers(); self.wfile.write(body)
    def do_GET(self): self._send(b"{}")
    def do_POST(self):
        q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self._send(json.dumps({"choices": [{"message": {"content": "<think>x</think>" + q["messages"][-1]["content"]}}]}).encode())
    def log_message(self, *a): pass
HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), H).serve_forever()
"""


@pytest.fixture
def fake_program(tmp_path, monkeypatch):
    """subprocess.Popen starts ``tmp_path/fake.py`` in place of llama-server."""
    popen = subprocess.Popen
    monkeypatch.setattr(server.subprocess, "Popen",
                        lambda command, **k: popen([sys.executable, str(tmp_path / "fake.py"), *command[1:]], **k))
    return tmp_path / "fake.py"


def test_the_server_answers_and_is_gone_afterwards(fake_program, tmp_path):
    fake_program.write_text(FAKE)
    with server.TranslationServer("x", "m.gguf", tmp_path / "log") as chat:
        assert chat([{"role": "user", "content": "你好"}]) == "你好"
        process = chat._process
        assert process.poll() is None
    assert process.poll() is not None


def test_a_server_that_stops_gives_its_reason(fake_program, tmp_path):
    fake_program.write_text("import sys; print('out of memory'); sys.exit(1)")
    with pytest.raises(server.TranslationServerError, match="out of memory"):
        server.TranslationServer("x", "m.gguf", tmp_path / "log").__enter__()


@pytest.mark.skipif(sys.platform != "win32", reason="a Windows job")
def test_the_server_ends_when_whisperjav_is_killed():
    code = ("import subprocess,sys,time;from whisperjav.quality_zh.server import _end_with_this_process as tie;"
            "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'],stdout=subprocess.DEVNULL);"
            "j=tie(p);print(p.pid,flush=True);time.sleep(60)")
    parent = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    child = parent.stdout.readline().strip()
    parent.kill()
    parent.wait()
    for _ in range(50):
        found = subprocess.run(["tasklist", "/FI", f"PID eq {child}", "/NH"], capture_output=True).stdout
        if child.encode() not in found:
            return
        time.sleep(0.1)
    pytest.fail("the child is still running")


# ---------------------------------------------------------------- set-up
def test_without_a_gpu_it_stops_before_anything_is_downloaded(tmp_path, monkeypatch):
    monkeypatch.setattr(models.install, "runtime_status",
                        lambda device: argparse.Namespace(use_gpu=False, reason="no GPU"))
    monkeypatch.setattr(models, "prepare", lambda *a: pytest.fail("it went on"))
    with pytest.raises(CrispASRSetupError, match="--mode lite"):
        QualityTranscriber(["zh-hant"], tmp_path, print).prepare()


def test_only_what_the_languages_need_is_downloaded(tmp_path, monkeypatch):
    fetched = []
    monkeypatch.setattr(models.install, "ensure_model", lambda m: fetched.append(m) or tmp_path / m.filename)
    monkeypatch.setattr(models.install, "stage_model", lambda path, *_a, **_k: path)
    monkeypatch.setattr(models, "llama_server", lambda log: fetched.append("server") or tmp_path / "llama-server")
    monkeypatch.setattr(models, "conversion_tables", lambda: fetched.append("tables") or {})
    assert models.prepare(tmp_path, print, ["ja"]).sakura is None
    assert fetched == [models.WHISPER, models.QWEN]
    fetched.clear()
    models.prepare(tmp_path, print, ["zh-hans", "ja"])
    assert fetched == ["server", *models.MODELS]


def test_the_pinned_files_are_pinned():
    for sha256 in [m.sha256 for m in models.MODELS] + [models.LLAMA_SHA256, *models.OPENCC_TABLES.values()]:
        assert re.fullmatch("[0-9a-f]{64}", sha256)
    assert all(re.fullmatch("[0-9a-f]{40}", m.revision) for m in models.MODELS)


# ---------------------------------------------------------------- command line and GUI
def test_languages():
    assert parse_languages(DEFAULT_LANGUAGES) == ["zh-hant", "ja"]
    with pytest.raises(argparse.ArgumentTypeError):
        parse_languages("en")


def test_it_starts_without_pytorch():
    assert lite_mode_requested("a.mp4 --mode quality-zh".split())
    done = subprocess.run([sys.executable, "-c",
                           "import sys; import whisperjav.main, whisperjav.pipelines.quality_zh_pipeline;"
                           "print([x for x in ('torch', 'transformers') if x in sys.modules])",
                           "a.mp4", "--mode", "quality-zh"], capture_output=True, text=True, cwd=REPO, timeout=300)
    assert done.stdout.strip().endswith("[]"), done.stdout + done.stderr


def test_every_language_choice_in_the_gui_reaches_the_run(tmp_path):
    from whisperjav.webview_gui import api

    page = (Path(api.__file__).parent / "assets" / "index.html").read_text(encoding="utf-8")
    menu = page.split('<select id="quality-zh-languages"')[1].split("</select>")[0]
    choices = re.findall(r'<option value="([^"]+)"', menu)
    assert choices[0] == DEFAULT_LANGUAGES
    for choice in choices:
        assert parse_languages(choice) == choice.split(",")
        args = api.WhisperJAVAPI().build_args({
            "inputs": ["a.mp4"], "mode": "quality-zh", "quality_zh_languages": choice, "sensitivity": "n/a",
            "lite_languages": "ja", "output_dir": str(tmp_path)})
        assert args[args.index("--mode") + 1] == "quality-zh"
        assert args[args.index("--quality-zh-languages") + 1] == choice
        assert not {"--sensitivity", "--subs-language", "--lite-languages"} & set(args)


# ---------------------------------------------------------------- the pipeline
def test_the_pipeline_writes_chinese_first(tmp_path, monkeypatch):
    sf = pytest.importorskip("soundfile")
    from whisperjav.pipelines import quality_zh_pipeline

    class Transcriber:
        prepared = False

        def __init__(self, languages, temp_dir, log, device):
            self.languages = languages

        def prepare(self):
            self.prepared = True

        def transcribe(self, audio):
            assert self.prepared and audio.dtype == np.int16
            return [Line(0.5, 1.5, "はい")]

        def translate(self, lines):
            return {code: [Line(0.5, 1.5, code)] for code in self.languages}

    monkeypatch.setattr(quality_zh_pipeline, "QualityTranscriber", Transcriber)
    sf.write(tmp_path / "film.wav", np.zeros(32000, np.float32), 16000)
    pipeline = quality_zh_pipeline.QualityZhPipeline(str(tmp_path / "out"), str(tmp_path / "tmp"))
    result = pipeline.process({"path": str(tmp_path / "film.wav"), "basename": "film", "type": "audio", "duration": 2.0})
    pipeline.cleanup()

    chinese = tmp_path / "out" / "film.zh-hant.whisperjav.srt"
    assert chinese.read_text(encoding="utf-8").splitlines()[2] == "zh-hant"
    assert result["output_files"]["final_srt"] == str(chinese)
    assert (tmp_path / "out" / "film.ja.whisperjav.srt").exists()
    json.dumps(result)
