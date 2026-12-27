"""The lite mode (whisperjav/lite), without downloading a model."""

import argparse
import gzip
import hashlib
import re

import numpy as np
import pytest

from whisperjav.lite import cutting, models, onnx_wire, phrases, speech, subtitles, translate
from whisperjav.lite.run import DEFAULT_LANGUAGES, parse_languages
from whisperjav.lite.speech import Token

# ---------------------------------------------------------------- the model file
def _run(model: bytes, x):
    ort = pytest.importorskip("onnxruntime")
    return ort.InferenceSession(model, providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]


def test_shrink_and_widen_keep_what_the_model_computes():
    rng = np.random.default_rng(0)
    conv, bias = rng.normal(size=(96, 128, 1)).astype(np.float32), rng.normal(size=96).astype(np.float32)
    dense = rng.normal(size=(50, 128)).astype(np.float32)
    nodes = [onnx_wire.make_node("Conv", ["x", "conv", "bias"], ["c"], "c", {"kernel_shape": [1], "group": 1}),
             onnx_wire.make_node("Transpose", ["c"], ["t"], "t", {"perm": [0, 2, 1]}),
             onnx_wire.make_node("MatMul", ["t", "dense"], ["y"], "y")]
    tensors = [onnx_wire.make_tensor("conv", conv), onnx_wire.make_tensor("bias", bias),
               onnx_wire.make_tensor("dense", dense.T[:96])]
    model = onnx_wire.make_model(nodes, tensors, [onnx_wire.make_input("x", 3)], [onnx_wire.make_input("y", 3)])
    x = rng.normal(size=(2, 128, 30)).astype(np.float32)

    small = onnx_wire.shrink(model, 32)
    wide = onnx_wire.widen(small)

    exact, four, eight = _run(model, x), _run(small, x), _run(wide, x)
    assert len(small) < len(model) / 4
    assert np.linalg.norm(four - exact) < 0.15 * np.linalg.norm(exact)
    assert np.linalg.norm(eight - four) < 0.02 * np.linalg.norm(exact)


def test_the_searched_scale_beats_the_largest_value():
    weight = np.random.default_rng(1).standard_t(4, size=(128, 16)).astype(np.float32)
    packed, scales = onnx_wire.quantize_blocks(weight, 64)
    codes = np.stack([packed & 15, packed >> 4], -1).reshape(-1, 64).astype(np.float32) - 8
    error = ((codes * scales[:, None] - weight.T.reshape(-1, 64)) ** 2).sum()
    plain = np.abs(weight.T.reshape(-1, 64)).max(1, keepdims=True) / 7
    assert error < ((np.rint(weight.T.reshape(-1, 64) / plain) * plain - weight.T.reshape(-1, 64)) ** 2).sum()


def test_a_model_without_weights_to_shrink_is_refused():
    model = onnx_wire.make_model([onnx_wire.make_node("Relu", ["x"], ["y"], "r")], [],
                                 [onnx_wire.make_input("x", 2)], [onnx_wire.make_input("y", 2)])
    with pytest.raises(ValueError):
        onnx_wire.shrink(model)


# ---------------------------------------------------------------- downloads
def test_every_model_file_is_pinned():
    remotes = [m.onnx for m in models.SPEECH_MODELS.values()]
    remotes += [f for m in models.TRANSLATION_MODELS.values() for f in m.files.values()]
    assert all(re.fullmatch(r"[0-9a-f]{64}", r.sha256) for r in remotes)
    assert all(re.fullmatch(r"[0-9a-f]{40}", m.revision) for m in models.SPEECH_MODELS.values())


def test_download_unpacks_and_checks(tmp_path, monkeypatch):
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "a.gz").write_bytes(gzip.compress(b"model"))
    url, target = (tmp_path / "a.gz").as_uri(), tmp_path / "a"
    models._download(url, hashlib.sha256(b"model").hexdigest(), target)
    assert target.read_bytes() == b"model"
    with pytest.raises(models.LiteModelError, match="damaged"):
        models._download(url, "0" * 64, target)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(models.LiteModelError, match="offline"):
        models._download(url, "0" * 64, target)


# ---------------------------------------------------------------- sound to tokens
def test_the_spectrogram_does_not_depend_on_its_blocks(monkeypatch):
    audio = (np.random.default_rng(2).normal(size=50_123) * 3000).astype(np.int16)
    whole = speech.log_mel(audio)
    monkeypatch.setattr(speech, "_BLOCK", 37)
    assert np.allclose(speech.log_mel(audio), whole)
    assert np.allclose(speech.log_mel(audio.astype(np.float32) / 32768), whole)
    assert whole.shape == (50_123 // 160, 80)


@pytest.mark.parametrize("samples", [0, 100, 200])
def test_almost_no_sound_is_no_error(samples):
    assert speech.cut_points(speech.log_mel(np.zeros(samples, np.int16)), 12) == []


def test_cuts_cover_the_film_and_fall_in_the_pauses():
    mel = np.zeros((6000, 80), np.float32)
    for pause in range(700, 6000, 700):
        mel[pause:pause + 40] = -10
    ranges = speech.cut_points(mel, 12)
    assert ranges[0][0] == 0 and ranges[-1][1] == 6000
    assert all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))
    assert all(end - start <= 1200 for start, end in ranges)
    assert all(0 <= end % 700 <= 40 for _start, end in ranges[:-1])


def _decode(steps, offset=0.0):
    recogniser = speech.SpeechRecogniser.__new__(speech.SpeechRecogniser)
    recogniser.symbols = ["は", "い", ""]
    return recogniser._decode(np.eye(3, dtype=np.float32)[steps], offset)


def test_ctc_joins_repeats_and_drops_blanks():
    found = _decode([2, 0, 0, 2, 1, 2, 1], offset=10.0)
    assert [t.text for t in found] == ["は", "い", "い"]
    assert found[0].start == pytest.approx(10 + 0.08 + speech.EARLY_S)
    assert found[0].end == pytest.approx(10 + 0.24 + speech.EARLY_S)


def test_a_first_word_stuck_at_the_start_moves_to_its_sentence():
    found = _decode([0] + [2] * 50 + [1])
    assert found[0].start == pytest.approx(48 * 0.08 + speech.EARLY_S)


# ---------------------------------------------------------------- tokens to subtitles
def _tokens(text, start, step=0.1):
    return [Token(c, start + i * step, start + (i + 1) * step) for i, c in enumerate(text)]


def test_lines_end_at_sentence_marks_and_pauses(tmp_path):
    tokens = _tokens("そうですね。", 1.0) + _tokens("行きましょう", 2.0) + _tokens("待って。。", 8.0)
    lines = subtitles.to_lines(tokens, 10.0)
    assert [line.text for line in lines] == ["そうですね。", "行きましょう", "待って。"]
    assert all(a.end <= b.start for a, b in zip(lines, lines[1:]))
    assert all(line.end - line.start >= subtitles.SHORTEST_S - 1e-6 for line in lines)
    assert subtitles.to_lines([], 10.0) == []

    path = subtitles.write_srt(tmp_path / "a.srt", lines)
    back = subtitles.read_srt(path)
    assert [line.text for line in back] == [line.text for line in lines]
    assert [line.start for line in back] == pytest.approx([line.start for line in lines], abs=0.001)


def test_lines_of_moans_are_left_out_and_speech_is_kept():
    lines = [subtitles.Line(0, 1, "はぁ…はぁ…"), subtitles.Line(1, 2, "そうですね。")]
    assert [line.text for line in subtitles.spoken_only(lines)] == ["そうですね。"]


@pytest.mark.parametrize("tokens, expected", [
    (["明日", " ", "行く"], [("明日", 1.0, 1.5), ("行く", 2.0, 2.5)]),   # a space and half a second
    (["明日", "行く"], [("明日行く", 1.0, 2.0)]),
    (["3", ".", "5", "です"], [("3.", 1.0, 1.5), ("5です", 2.0, 3.0)]),
    (["「", "はい", "」", "と"], [("「はい」", 1.5, 2.0), ("と", 2.5, 3.0)]),
    (["。", "はい"], [("はい", 1.5, 2.0)]),
])
def test_marks_and_spaces(tokens, expected):
    timed = [Token(text, 1 + i / 2, 1.5 + i / 2) for i, text in enumerate(tokens)]
    assert cutting.cut(timed, 10.0) == expected


def test_a_line_without_a_translation_is_left_out():
    lines = [subtitles.Line(0, 1, "a"), subtitles.Line(1, 2, "b")]
    assert subtitles.with_texts(lines, ["", "x"]) == [subtitles.Line(1, 2, "x")]


# ---------------------------------------------------------------- translation
def test_chinese_punctuation():
    assert translate.wide_punctuation("好吧, 我們走. 你呢?") == "好吧，我們走。你呢？"
    assert translate.wide_punctuation("It is 3.5, OK?") == "It is 3.5, OK?"


def test_english_is_tidied():
    assert translate.tidy_english("i think so") == "I think so"
    assert translate.tidy_english("ああ") == ""
    assert len(translate.tidy_english("ah" * 50)) < 10
    assert translate.tidy_english("It cost 1000000 yen.") == "It cost 1000000 yen."


def test_stock_lines_are_whole_sentences_only():
    assert phrases.stock_line("やめないで。")["zh-hant"] == "不要停。"
    assert phrases.stock_line("だめ、だめ！") == phrases.stock_line("だめ。")
    assert phrases.stock_line("やめないでほしいと言われた。") is None
    assert phrases.stock_line("だめ？") is None  # a question is not the same line
    assert phrases.stock_line("気持ちいいの？")["en"].endswith("?")
    assert phrases.stock_line("。") is None


def test_the_stock_table_is_complete():
    assert len(phrases._STOCK) > 50
    for pattern, translations in phrases._STOCK:
        assert list(translations) == ["en", "zh-hant", "zh-hans"] and all(translations.values()), pattern.pattern


def test_only_katakana_is_read_as_the_verb():
    assert phrases.plain_wording("もうイきそう") == "もう絶頂しそう"
    for ordinary in ("学校にいく", "そういった話", "イギリスにいった", "イタリア", "マイク", "イクラ", "バイク"):
        assert phrases.plain_wording(ordinary) == ordinary


class _FakeModel:
    def __init__(self, name, calls):
        self.name, self.calls = name, calls

    def __call__(self, texts):
        self.calls.append((self.name, list(texts)))
        return [f"{self.name} {i}" for i, _text in enumerate(texts)]


def test_sentences_are_translated_once_and_chinese_comes_from_english(monkeypatch):
    calls = []
    monkeypatch.setattr(translate, "translation_files", lambda pair, log: pair)
    monkeypatch.setattr(translate, "MarianTranslator", lambda pair: _FakeModel(pair, calls))
    out = translate.SubtitleTranslator()(["雨だ。帰ろう。", "雨だ。", "だめ。"], ["zh-hant", "en"])
    assert calls == [("ja-en", ["雨だ。", "帰ろう。"]), ("en-zh-hant", ["Ja-en 0", "Ja-en 1"])]
    assert out["en"][:2] == ["Ja-en 0 Ja-en 1", "Ja-en 0"]
    assert list(out) == ["zh-hant", "en"]
    assert len(out["en"]) == len(out["zh-hant"]) == 3
    assert out["en"][2] == phrases.stock_line("だめ。")["en"]


# ---------------------------------------------------------------- the command line
def test_languages():
    assert parse_languages(DEFAULT_LANGUAGES) == ["ja", "en", "zh-hant"]
    assert parse_languages("Chinese, zh, en") == ["zh-hant", "en"]
    with pytest.raises(argparse.ArgumentTypeError):
        parse_languages("ja,fr")
