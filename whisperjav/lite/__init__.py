"""WhisperJAV Lite: Japanese subtitles, and their English and Chinese translations, from model files about a hundred
times smaller than Whisper large-v2, on an ordinary CPU.

  speech.py       audio -> timed Japanese text (Kitsune-Transcribe, a CTC FastConformer, on ONNX Runtime)
  marian.py       text -> text (Mozilla's Firefox Translations models, on ONNX Runtime)
  phrases.py      stock lines and wordings those models do not know
  translate.py    subtitles: Japanese -> English -> Chinese
  subtitles.py    timed text -> subtitle lines, and SRT files
  models.py       the pinned model files: download, check, shrink
  onnx_wire.py    the shrinking itself
  run.py          one media or subtitle file from start to end; also ``python -m whisperjav.lite``

Nothing here may import torch or transformers: loading them takes longer than transcribing a short film.
"""


MODES_WITHOUT_PYTORCH = ("lite", "quality-zh")


def lite_mode_requested(argv) -> bool:
    """Whether these command-line arguments run --mode lite (or quality-zh) and nothing that needs PyTorch.

    whisperjav.main asks before it imports the other pipelines. "No" is always safe: the run then only starts slower.
    """
    mode = None
    for at, argument in enumerate(argv):
        if argument == "--mode":
            mode = argv[at + 1] if at + 1 < len(argv) else None
        elif argument.startswith("--mode="):
            mode = argument.split("=", 1)[1]
        elif argument.startswith(("--ens", "--pipe", "--check", "--asr", "-h", "--he")):
            return False
    return mode in MODES_WITHOUT_PYTORCH
