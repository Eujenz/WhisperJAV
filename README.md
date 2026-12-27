# WhisperJAV Lite

把日文影片做成中文字幕，全程在自己的電腦上執行，不需要帳號或付費。這是從
[WhisperJAV](https://github.com/meizhong986/WhisperJAV) 改出來的自用版，只保留兩個模式：

| 模式 | 做法 | 速度 | 需要 |
|---|---|---|---|
| **高品質中文** `quality-zh` | Whisper large-v2、Qwen3-ASR 和一個小模型一起聽寫，再由 Sakura-14B 翻譯 | 2 小時 26 分的影片約 14 分鐘；台詞多的會更久 | CrispASR 能用的顯示晶片，約 12 GB 可用記憶體 |
| **快速** `lite` | 小型聽寫模型，加上日翻英、英翻中兩個小模型 | 2 小時 7 分的影片 23 秒 | 一般處理器 |

速度是在 Intel Core Ultra X7 358H（Arc B390，沒有 NVIDIA 顯示卡）上量的。快速模式的中文經由英文轉譯，比較直譯。

## 使用

開啟視窗：

```powershell
python -m whisperjav.webview_gui.main
```

把影片或資料夾拖進視窗，選模式和語言，按「開始」。也可以用命令列：

```powershell
python -m whisperjav "D:\影片" --mode quality-zh --languages zh-hant,ja
```

## 會產生哪些檔案

- 影片旁邊（或你指定的資料夾）**只會有字幕檔**：`片名.zh-hant.whisperjav.srt`、`片名.ja.whisperjav.srt` 等。
- 已經存在的字幕不會被改動，除非勾選「重新製作並覆蓋」（`--overwrite`）。
- 上一次執行的紀錄在 `%USERPROFILE%\.cache\whisperjav\run\last-run.log`，每次執行會覆蓋。
- 影片資料夾裡如果有 `投稿送邀请码.txt` 這類檔案，那是下載包附帶的廣告，不是這個程式寫的。

## 安裝

需要 Windows、Python 3.10 以上和 PATH 裡的 FFmpeg：

```powershell
pip install -e .
```

第一次使用會自動下載模型：高品質模式約 12.7 GB，快速模式約 0.3 GB。

## 授權

程式是 MIT 授權，保留原作者的[授權聲明](LICENSE)。快速模式的聽寫模型和 Sakura 翻譯模型**只能用於非商業用途**，其他模型與元件見
[NOTICES](NOTICES)。

開發紀錄和量測方法：[lite](docs/research/lite_mode/README.md)、[quality-zh](docs/research/quality_zh/README.md)。
