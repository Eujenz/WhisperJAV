"""WhisperJAV Lite: Japanese subtitles, and their English and Chinese translations, from model files about a hundred
times smaller than Whisper large-v2, on an ordinary CPU.

  speech.py       audio -> timed Japanese text (Kitsune-Transcribe, a CTC FastConformer, on ONNX Runtime)
  marian.py       text -> text (Mozilla's Firefox Translations models, on ONNX Runtime)
  phrases.py      stock lines and wordings those models do not know
  translate.py    subtitles: Japanese -> English -> Chinese
  cutting.py      where timed text is cut into subtitles
  sounds.py       which lines are only moans or breathing
  subtitles.py    timed text -> subtitle lines, and SRT files
  models.py       the pinned model files: download, check, shrink
  onnx_wire.py    the shrinking itself
  run.py          one media or subtitle file from start to end; also ``python -m whisperjav.lite``

Nothing here may import torch or transformers: loading them takes longer than transcribing a short film.
"""
