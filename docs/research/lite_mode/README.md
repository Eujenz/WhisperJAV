# lite 模式：開發與測試記錄

日期：2026-12-26。程式在 [`whisperjav/lite/`](../../../whisperjav/lite/)，設計決定的摘要在
[`whisperjav/pipelines/AGENTS.md`](../../../whisperjav/pipelines/AGENTS.md)，使用方法在 [README](../../../README.md#lite)
和 [CLI Reference](../../en/user-guide/cli-reference.md)。這份文件記錄當初的目標、做法、量到的數字和已知限制。
全部數字也存在 [`results.json`](results.json)。

## 1. 目標與結論

目標是找出比現有模型**輕 100 倍、快 100 倍**的做法，並能把日語影片翻成中文和英文字幕。

| | `--mode balanced`（large-v2） | lite | 倍數 |
|---|---|---|---|
| 語音模型檔案 | 3,087 MB | 30.5 MB | 101 |
| 18 分鐘的影片 | 499 秒，只有日文 | 5.1 秒，日、英、繁中 | 97 |
| 18 分鐘的影片，兩邊都只有日文 | 499 秒 | 3.9 秒 | 129 |
| 2 小時 7 分的影片 | 3,630 秒，只有日文 | 23 秒，日、英、繁中 | 156 |

lite 有多次量測的，表中取中位數。讀這張表還要知道三件事：

- **比較都在同一顆 CPU 上做**（Intel Core Ultra X7 358H，沒有 NVIDIA 顯示卡）。有顯示卡時 balanced 會快很多，差距會變小。
- **101 倍是檔案大小**，參數量是少約 30 倍（見第 3 節）。
- **長片是短片重複 7 次**，重複的句子只翻譯一次。1,593 句全都不同時，翻譯含載入要 6.6 秒，推估全片約 28 秒、約 130 倍。

從主程式執行 `--mode lite` 會多約 2 秒（短片 7.1 秒，長片 25.3 秒）。同一天稍後用 `measure.py` 重量，短片是 3.7～4.0 秒，
長片 18.9 秒；上表保留較慢的那一組，因為它和 balanced 是在同一段時間量的。

## 2. 做法

1. FFmpeg 取出 16 kHz 單聲道聲音。
2. 在最安靜的地方把整部片切成最長 12 秒的小段，每個 CPU 核心同時處理一段。
3. 語音模型（CTC）每 80 毫秒輸出一個符號或「沒有」，一次得到文字、時間，以及哪裡沒有人說話。
4. 依句末標點和停頓斷成字幕，只有呻吟或呼吸聲的字幕行不輸出。
5. 日文翻成英文，英文再翻成中文。常見的短句直接查對照表。

| 用途 | 模型 | 大小 | 授權 |
|---|---|---|---|
| 語音，`tiny`（預設） | [Kitsune-Transcribe P-0.05B](https://huggingface.co/Multy123/kitsune-transcribe-p0.05b-ja) | 30.5 MB | CC BY-NC 4.0，**僅限非商業用途** |
| 語音，`small` | [Kitsune-Transcribe P-0.1B](https://huggingface.co/Multy123/kitsune-transcribe-p0.1b-ja) | 63.2 MB | 同上 |
| 日→英、英→繁中、英→簡中 | [Firefox Translations](https://github.com/mozilla/translations)（base-memory） | 每個約 44 MB | MPL 2.0 |

語音模型是從 NVIDIA 的 Parakeet 日語模型（CC BY 4.0）縮小而來。原始下載檔是 209 MB 的 float32，第一次執行時由
`onnx_wire.shrink` 壓成 4 位元，只保留小檔。

## 3. 為什麼能差到百倍

**檔案大小**是兩個因素相乘：參數從約 15.4 億減到 5,200 萬（約 30 倍），每個參數從 2 bytes 減到約 0.58 bytes（約 3.4 倍）。

**速度**的來源如下。只有標明「實測」的項目單獨量過，其餘是依原理推估：

- 模型小，每秒聲音的運算量少很多。這是最大的一項，粗估約 30 倍。
- CTC 一次輸出全部文字；Whisper 要一個字一個字生成，還同時保留兩種候選（beam 2）。
- 不必把每段補滿 30 秒，也不需要另外偵測人聲和對齊時間。
- 每段用一個核心、多段並行，比所有核心一起處理一段快約 2 倍（實測，第 6 節）。
- 不載入 PyTorch，主程式從約 14 秒降到約 7 秒（實測，短片）。

## 4. 測試方法

**測試片是合成的，沒有用真實影片測過。** `make_test_film.py` 用固定亂數種子從兩個公開語料產生全部材料，重跑會得到逐位元相同的
`film_noisy.wav`：

- **JVNV**（演員的情緒語音，含叫聲與嘆息，CC BY-SA 4.0）：隨機 200 句，共 28.3 分鐘。
- **FLEURS**（朗讀，CC BY 4.0）：日語測試集隨機 120 句，共 25.5 分鐘。
- **測試片**（18.25 分鐘）：前 110 句 JVNV，音量隨機，中間隔 0.25～14 秒，加上訊噪比 12 dB 的粉紅噪音。
- **長片**（2 小時 7 分）：上面那支重複 7 次。

語音模型公布的訓練資料清單裡沒有這兩個語料。錯誤率用專案自己的 [`subeval`](../../../subeval/README.md) 計算。

### 重做一次

在 repo 根目錄、已裝好 WhisperJAV 的環境裡執行，`WORK` 換成任一個空資料夾（約需 2 GB）：

```bash
pip install soundfile pyarrow psutil sacrebleu opencc
python docs/research/lite_mode/make_test_film.py WORK         # 第一次下載約 1.3 GB，之後約 35 秒
python docs/research/lite_mode/score_speech.py WORK           # 約 20 秒
python docs/research/lite_mode/score_translation.py WORK      # 約 15 秒
python docs/research/lite_mode/measure.py PYTHON -m whisperjav.lite WORK/film_noisy.wav --output-dir WORK/tiny
python -m subeval score WORK/ref/film_noisy.srt WORK/tiny/film_noisy.ja.srt
```

`PYTHON` 是 python 執行檔的完整路徑。對照組是
`python -m whisperjav.main WORK/film_noisy.wav --mode balanced`，在這台電腦上短片約 8 分鐘、長片約 1 小時。

## 5. 準確度

### 整支測試片

| | 錯誤率 | 聽錯 | 漏掉 | 多出 | 完全漏掉的句子（共 110 句） |
|---|---|---|---|---|---|
| balanced（large-v2） | 33.2 % | 10.5 % | 14.5 % | 8.2 % | 7 |
| lite `tiny` | 13.7 % | 4.9 % | 3.3 % | 5.5 % | 0 |
| lite `small` | 11.4 % | 3.6 % | 1.5 % | 6.3 % | 0 |

### 這不代表 lite 的模型比 Whisper 準

模型作者公布的四個標準測試集平均錯誤率（[模型說明頁](https://huggingface.co/Multy123/kitsune-transcribe-p0.05b-ja)）正好相反：

| 模型 | 平均錯誤率 |
|---|---|
| lite `tiny`（未壓縮） | 16.35 % |
| lite `small`（未壓縮） | 11.45 % |
| Whisper large-v3 | 10.65 % |
| Whisper large-v3-turbo | 10.09 % |

所以在一般清楚的語音上，`tiny` 的錯誤約是 Whisper 大模型的 1.5 倍，`small` 則很接近。測試片上 balanced 最大的失分是漏掉語音，
而不是聽錯；這是一支有噪音、音量忽大忽小、句子之間有長停頓的片，**真實影片會偏向哪一邊，目前不知道**。

### 逐句測試（`score_speech.py`）

| | JVNV 錯誤率 | FLEURS 錯誤率 | 第一個字的時間誤差中位數 |
|---|---|---|---|
| `tiny` | 12.3 % | 16.2 % | −0.05／−0.10 秒 |
| `small` | 14.7 % | 13.1 % | −0.03／−0.10 秒 |

`subeval` 在測試片上顯示 lite 的字幕開頭晚約 1.0 秒（balanced 0.3 秒）。逐句量第一個字和實際出聲的差距則不到 0.1 秒，因此推論：
標準答案把句首的叫聲或嘆息也算進句子，lite 則從第一個字開始。字幕結尾的誤差中位數兩者都約 0.14 秒。

### 翻譯（日→中，Tatoeba 1,500 句，越高越好）

| | chrF | BLEU |
|---|---|---|
| **lite（經英文）** | 28.0 | 32.9 |
| `guxiangzhuier/opus-mt-ja-zh-jav-ct2-int8`（直接翻，80 MB） | 22.1 | 25.3 |
| `ruozhi521/shiyin-mt-ja-zh-onnx`（直接翻，217 MB，只測 300 句） | 39.9 | 46.0 |

第三個模型的訓練資料含 Tatoeba，分數偏高，不能直接比較；檔案也大得多。Mozilla 沒有日→中模型，所以經過英文。
這些模型都沒學好成人影片的用語，因此另外寫了 `phrases.py` 的對照表。

## 6. 試過的選項

| 選項 | 結果 | 決定 |
|---|---|---|
| 權重 4 位元，每 32／64／128／256 個共用一個比例 | 33.7／30.5／28.9／28.1 MB；測試片錯誤率 13.9／13.3／14.5／19.6 % | 用 64 |
| 權重 8 位元 | 54.8～56.4 MB，錯誤率約 14 %，沒有比較準 | 不用 |
| 磁碟存 4 位元，載入後展成 8 位元 | 數值相同，快約 30 % | 採用 |
| 1 執行緒 × 16 段並行，對 16 執行緒 × 1 段 | 287～337 倍速，對 127～174 倍速 | 採用前者 |
| 每段最長 8／12／20／28 秒（`tiny`） | 測試片錯誤率 14.3／13.6／13.3／13.0 %，速度相近 | 用 12，字幕行較多、較短 |
| 切點兩側多給一些聲音 | 切點附近的字變差 | 不用 |
| Intel 內顯（OpenVINO） | 辨識只要約 0.6 秒，但每次執行要先編譯約 7 秒，快取會當掉 | 不用 |
| Mozilla 的日→英模型 tiny／base-memory／base | 25／44／60 MB；Tatoeba BLEU 34.5／35.2／36.3 | 用 base-memory |

每段長度那一列是用當時的版本量的，之後斷句和過濾還有修改，所以和第 5 節的數字略有出入。

Moonshine tiny ja、SenseVoice、ReazonSpeech Zipformer、Kanaria 和完整的 Parakeet 0.6B 只看過公開資料，沒有實測。

## 7. 已知限制

- **沒有用真實影片驗證過。**
- **翻譯偏直譯，有時意思相反。** 例如「ちょっと待って、まだ準備が」（還沒準備好）會變成「我們還準備好了」。
  要保留的字幕應該改用 AI 翻譯。
- **語音模型僅限非商業用途。**
- 只聽得懂日語，沒有靈敏度設定，也不能當作 Ensemble 的其中一輪。
- 長片約用 1.9 GB 記憶體。

## 8. 改到的地方

- 新增：`whisperjav/lite/`（10 個檔案）、`whisperjav/pipelines/lite_pipeline.py`、`tests/test_lite_mode.py`（38 項測試）。
- 命令列：`--mode lite`、`--lite-languages`、`--lite-model`、`--translate-provider lite`，以及獨立指令 `whisperjav-lite`。
- `main.py` 在 lite 模式下略過 PyTorch 相關的啟動步驟；其他模式的流程和預設值不變。
- 翻譯工具和圖形介面都多了 lite 選項。
- 當時整套 206 個測試檔中有 8 個失敗，在未修改的 1.10.4 上也以同樣方式失敗，和 lite 無關。
