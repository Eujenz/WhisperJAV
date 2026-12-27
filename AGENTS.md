# AGENTS.md: WhisperJAV Lite

The owner's own edition of WhisperJAV: two modes, one small window, nothing else. Reply to the owner in Traditional
Chinese; code and commit messages are in English.

## Map

| Where | What |
|---|---|
| `whisperjav/app.py` | the run: finds films, writes subtitle files, command line, `--events` for the window |
| `whisperjav/webview_gui/` | the window (pywebview); starts `python -m whisperjav --events` and shows what it says |
| `whisperjav/quality_zh/` | the best Chinese, on the GPU |
| `whisperjav/lite/` | the fast mode, on the processor; quality_zh uses its small model and subtitle code too |
| `whisperjav/crispasr/` | the CrispASR library and its model files, for quality_zh |
| `docs/research/` | why each part is as it is, with measurements |

## Rules

- **Beside a film the program writes subtitle files and nothing else.** Logs and temporary files go to
  `~/.cache/whisperjav/run`. `tests/test_app.py` checks this.
- **A finished subtitle file is the owner's.** It is changed only with `--overwrite`; never delete or filter results
  without a yes.
- Nothing may import torch or transformers: starting must take a moment, not ten seconds.
- `end_with_this_process` (quality_zh/server.py) ties the translation server to the run, and the run to the window.
  Keep it: a server left behind holds 9 GB.
- One heavy run at a time. Before testing on the GPU, check that the owner is not running films.
- The owner's shortcut runs `whisperjav.webview_gui.main` straight from the main folder. Do not edit that folder while
  films are being done; work in a git worktree.
- Film dialogue is copyrighted: it stays out of git (`docs/research/translation_exam/` is ignored).
- Push to `origin` (the owner's public fork) only, never to `upstream`.

## Test

```
python -m pytest
```

Needs no model, GPU or network. The versions this was last run with: Python 3.13, numpy 2.5.2, onnxruntime 1.29.0,
tokenizers 0.23.3, faster-whisper 1.2.1, crispasr 0.8.53+vulkan, pywebview 6.2.1.
