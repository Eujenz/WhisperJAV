# quality-zh 模式（高品質中文）：開發與測試記錄

日期：2026-12-26。程式在 [`whisperjav/quality_zh/`](../../../whisperjav/quality_zh/)，設計決定的摘要在
[`whisperjav/pipelines/AGENTS.md`](../../../whisperjav/pipelines/AGENTS.md)，使用方法在 [README](../../../README.md#quality-chinese)
和 [CLI Reference](../../en/user-guide/cli-reference.md)。測試用的影片台詞有版權，所以考題、逐句結果和字幕都不在 repo 裡，這裡只有數字。

## 1. 目標與結論

lite 很快，但它的中文偏直譯、常錯。這個模式的目標相反：在一台沒有 NVIDIA 顯示卡的筆電上，不連網、不付費，做出最好的中文字幕。

測試電腦：Intel Core Ultra X7 358H，內建顯示晶片 Arc B390，31.5 GB 記憶體。測試片是一部 2 小時 26 分的真實影片。

| | 整部片的時間 | 盲測 |
|---|---|---|
| 原版：`--mode balanced`（CPU）加本機 `gemma3:12b` | 約 58 分 | 勝 4 |
| quality-zh | 13 分 41 秒 | **勝 30**，另有 26 題平手 |

讀這張表要知道：

- 盲測用的是試做版（見第 5 節）。**由 AI（Claude）評分，不是人**，而且只有一部片、60 個片段。評分時看不到哪一份是哪一邊，左右位置隨機。
- 原版在有 NVIDIA 顯示卡的電腦上會快很多；`gemma3:12b` 是跑在 llama.cpp 上，用原版自己的提示詞和程式。
- 詞彙規則（第 4 節）是看著同一部片調的，在別的片上效果會比較小。

## 2. 做法

1. FFmpeg 取出聲音，Silero 找出有人說話的地方。
2. **Whisper large-v2** 在顯示晶片上聽寫，作為底稿。同時 lite 的 `small` 模型在 CPU 上也聽一遍。
3. `small` 聽到整句、但 large-v2 沒寫的地方，再給 large-v2 聽第二次。
4. **Qwen3-ASR** 逐句再聽一遍。
5. 合併：底稿缺的句子由 Qwen 補，兩者不同時選比較像 `small` 的那一份。`small` 是不會編造句子的 CTC 模型，所以由它當裁判。
6. **Sakura-14B** 每次翻最多 10 句，並附上前 10 句。
7. 用 OpenCC 的字典轉成繁體，調整顯示時間，寫成 SRT。

| 用途 | 模型 | 下載 | 授權 |
|---|---|---|---|
| 聽寫底稿 | [Whisper large-v2](https://huggingface.co/ggerganov/whisper.cpp)（q8_0） | 1.66 GB | MIT |
| 聽寫補漏 | [Qwen3-ASR 1.7B ja-anime](https://huggingface.co/cstr/qwen3-asr-1.7b-ja-anime-GGUF)（q8_0） | 2.51 GB | Apache-2.0（模型頁所列；它的訓練資料是 GPL-3.0） |
| 裁判、時間 | lite 的 `small` | 0.39 GB（壓縮後保留 63 MB） | CC BY-NC 4.0，**僅限非商業用途** |
| 翻譯 | [Sakura-14B-Qwen3-v2.0beta1](https://huggingface.co/SakuraLLM/Sakura-14B-Qwen3-v2.0beta1-GGUF)（IQ4_XS） | 8.18 GB | CC BY-NC-SA 4.0，**僅限非商業用途** |
| 執行翻譯模型 | [llama.cpp](https://github.com/ggml-org/llama.cpp) b13718（Vulkan） | 31 MB | MIT |
| 簡轉繁 | [OpenCC](https://github.com/BYVoid/OpenCC) 1.1.9 的字典 | 1 MB | Apache-2.0 |

## 3. 選擇模型的根據

**聽寫**，60 句有噪音的表演語音（字元錯誤率，越低越好）：

| Whisper turbo | Qwen3-ASR ja-anime | Whisper large-v2 | anime-whisper |
|---|---|---|---|
| 9.7 % | 11.0 % | 11.1 % | 12.3 % |

單句分數很接近，差別在整部片：turbo 漏掉較多句子。先試過以 Qwen 為底稿，盲測和只用 large-v2 打平（13 比 13，19 題平手）；
改成以 large-v2 為底稿、Qwen 補漏後是 19 比 7（34 題平手，雙尾符號檢定 p = 0.029）。

**翻譯**，兩份各 50 句的考題（chrF，越高越好；第二份在調整規則時沒有看過）：

| 模型 | 第一份 | 第二份 |
|---|---|---|
| **Sakura-14B-Qwen3 v2.0beta1** | 31.3 | **38.2** |
| GalTransl-14B | 31.7 | 34.9 |
| Hy-MT3 | 28.5 | 34.5 |
| Sakura-GalTransl-7B v3.7 | 33.6 | 30.3 |

參考譯文由 AI 起草，不是人工翻譯，所以分數只適合拿來比較彼此。Hy-MT3 的授權允許商業使用，如果之後需要，可以改用它，代價是譯文較生硬。

## 4. 詞彙規則

模型常把這類影片裡的「行く」譯成「去」。`wording.py` 把符合的寫法改成片假名（イク），再由術語表指定譯法。規則刻意訂得窄：
前面有「に、へ、まで」等助詞的「行く」不動。加上規則後，Sakura-14B 的分數從 29.3／35.9 升到 31.3／38.2。

## 5. 正式版和試做版的對照

上面的盲測和考題都是用試做的腳本量的。搬進 WhisperJAV 後這樣核對：

- **合併**：同樣的輸入，562 行逐行相同。
- **翻譯**：同樣的日文，抽前 200 句，中文逐字相同。
- **整部片**，從 `--mode quality-zh` 執行：13 分 41 秒（聽寫 7 分 44 秒，翻譯 5 分 49 秒），寫出 576 條中文字幕；
  沒有重疊、沒有短於 0.5 秒、沒有殘留日文，2 條超過 30 字。
- 整部片的日文和試做版不完全相同：試做版的 562 句裡有 543 句一樣，正式版共 579 句。推測是兩邊取出聲音的方式略有不同。
  翻譯會參考前文，所以約三分之一的中文句子用字不同。**正式版的整片字幕沒有再做一次盲測**；粗看差異，兩邊各有較好的句子。

翻譯伺服器會跟著主程式一起結束，主程式被強制關閉時也一樣（`tests/test_quality_zh.py` 有測）。

**說話者標籤（2026-12-27）。** Whisper 會自己加上「(娘)」「お母さん「…」」「父)」這類說話者標籤，但它分不出是誰在說話，
標籤是猜的，翻譯模型又會照著翻。現在合併三份聽寫之前就先去掉標籤、保留台詞（`fuse.py` 的 `without_labels`）。
拿 40 部片的 30,868 句日文稿核對：改了 867 句，抽看其中 45 句沒有誤刪台詞；有 3 句標籤沒去掉，因為是當成名字用的少見稱呼。
同一段 150 秒的聲音，修改前 25 句、修改後 24 句，標籤從 18 個變成 0 個，台詞大致相同。

## 6. 已知限制

- **需要 CrispASR 能用的顯示晶片**，否則一開始就停止並建議改用 lite。只在上面那台 Windows 電腦（Intel、Vulkan）測過；
  NVIDIA、AMD、Linux、Mac 都沒有測。Linux 和 Mac 要自己安裝 llama.cpp。
- 翻譯時模型約占 9 GB 記憶體（顯示晶片與系統共用時）。顯示卡記憶體不夠時，llama.cpp 會把一部分留在 CPU，會變慢。
- 仍會出錯：人稱（你、我、她）、把名字聽成一般詞、省略主語的句子。
- 只支援日語語音，只輸出中文和日文。
