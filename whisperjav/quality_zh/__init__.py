"""--mode quality-zh: the best Chinese subtitles WhisperJAV makes on one ordinary PC with a GPU, offline.

  models.py       the pinned files: three models, the translation server, the Chinese character tables
  speech.py       audio -> three Japanese transcripts (Whisper large-v2, Qwen3-ASR, and Lite's small model)
  fuse.py         the three -> one transcript
  wording.py      the rules around the translation model: what is not translated, readings, Chinese characters
  server.py       llama.cpp's llama-server, started for the run and gone with it
  translate.py    Japanese lines -> Chinese lines, with the lines before them as context
  run.py          one film's audio from start to end

Nothing here may import torch or transformers (see whisperjav/lite). Measurements and why each part is there:
docs/research/quality_zh/README.md.
"""

MODE = "quality-zh"
