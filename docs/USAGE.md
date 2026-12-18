# DialySight 使用教學

這份文件只講「怎麼操作」。設計理由見 [README](../README.md) 與 [architecture.md](architecture.md)。

```
床邊主機（相機）                    院內網路                        護理站電腦
run_demo.py                     只有文字，沒有影像                nurse_station.py
影像只在這裡處理  ── 事件 + 每 5 秒心跳 ──▶  /ingest  ──▶  瀏覽器開 http://localhost:8420
```

---

## 0. 第一次使用（只做一次）

```bash
pip install -r requirements.txt
python scripts/selftest.py        # 55 項全過 = 環境沒問題
```

> Windows 終端機出現 `UnicodeEncodeError` 是終端機編碼問題，不是程式壞了。
> PowerShell 先執行 `$env:PYTHONIOENCODING="utf-8"` 再跑一次。

---

## 1. 選一種跑法

| 我想… | 怎麼做 |
|---|---|
| **A. 只看護理站畫面**（沒有影片、沒有鏡頭） | `python scripts/nurse_station.py --demo`，瀏覽器開 http://localhost:8420 |
| **B. 床邊 + 護理站在同一台電腦**（demo 最常用） | 見下方，**不用改任何設定** |
| **C. 床邊和護理站在不同電腦** | 見下方，要改床邊 config 的一行 |

### B. 同一台電腦

開兩個終端機：

```bash
# 終端機 1：護理站
python scripts/nurse_station.py

# 終端機 2：床邊（用錄好的影片）
python scripts/run_demo.py --video data/clips/clip_03_gradual_drift.mp4 --show
```

瀏覽器開 http://localhost:8420，Bed 07 會出現在床位總覽。影片播完時，床邊會送出「治療結束」，
「紀錄整理」頁就會多一份草稿。

> config 預設就送到 `http://localhost:8420/ingest`。沒開護理站也沒關係，床邊照常偵測，
> 事件一樣寫進本機的 `results/events_Bed07.jsonl`。

### C. 不同電腦

1. 在**護理站電腦**啟動 `python scripts/nurse_station.py`。它會印出這台電腦的網址，例如：
   ```
   1. 用瀏覽器打開      http://localhost:8420
      同網路的其他電腦  http://192.168.1.23:8420
   2. 床邊主機要把資料送到這裡：
      別台電腦    床邊 config 的 sink.http 改成 http://192.168.1.23:8420/ingest
   ```
   不知道本機 IP 也沒關係，照它印的抄就好。有多個 IP 時，選跟床邊同一個網段的（通常是 `192.168.` 開頭）。
   也可以自己查：PowerShell 執行 `ipconfig`，看「IPv4 位址」。
2. 在**床邊電腦**打開 `config/default.yaml`，把 `sink.http` 那一行的 `localhost` 換成上面的 IP。
3. 床邊照常執行 `run_demo.py`。
4. 連不上時，先確認兩台在同一個網路，以及護理站電腦的 Windows 防火牆允許 Python 使用 8420 port。

---

## 2. 床邊畫面

```bash
python scripts/run_demo.py --video data/clips/clip_03_gradual_drift.mp4 --show    # 即時視窗
python scripts/run_demo.py --video data/clips/clip_03_gradual_drift.mp4 --out results/demo.mp4   # 輸出影片
python scripts/run_demo.py --video 0 --config config/webcam.yaml --show           # 筆電鏡頭
```

預設是**英文＋白底**。視窗裡按 **L** 切換中文／英文，按 **N** 循環亮度（白 → 深 → 更暗 → 夜視），按 **Q** 結束。

### 狀態怎麼看

| 畫面上 | 意思 | 會通知護理站嗎 |
|---|---|---|
| 建立基準 | 前 30 秒學這位病人的靜止姿態，病人請保持不動 | 否 |
| NORMAL（綠） | 手臂在基準範圍內 | 否 |
| WATCHING（黃） | 偏離超過 0.15，正在確認，進度條跑滿 5 秒才升級 | 否，只記錄 |
| ALERT（紅） | 偏離持續 5 秒以上 | **是** |
| 冷卻 | 回到 0.10 以下 3 秒後解除，之後 30 秒不重複響 | 否 |
| 無法判定（灰、斜線） | 看不到穿刺側手臂。**這不是「正常」，是「看不到」** | 否，但護理站會標出來 |

另有**快通道**：突然坐起、手臂大幅移動，不到 1 秒就通知，不受上面的流程影響。

### 各區塊

- **影像**：灰色虛線是治療開始時的手臂位置，彩色實線是現在的位置，旁邊標著偏離量。
- **狀態卡**：說明為什麼還沒通知、或已經通知多久。
- **趨勢圖**：最近 90 秒的偏離量，上面有進入與退出兩條門檻線；正在上升時會預估約幾秒後越過門檻。
- **訊號投票**、**雙通道**：各訊號目前的分數，以及慢通道、快通道的狀態。
- **底部**：整段治療的時間軸（色帶就是狀態，刻度是事件），以及裝置、FPS、CPU。

---

## 3. 護理站

瀏覽器開 http://localhost:8420。預設是**英文＋亮色**，右上角有語言與亮度按鈕（這台瀏覽器會記住上次的選擇；
要預設中文就在啟動前設環境變數 `DIALYSIGHT_LANG=zh`）。**第一次使用**：
1. 左下角點名字，換成你的名字（確認告警、簽核時會記下來）。
2. 點左下角「提示音」打開聲音。瀏覽器規定網頁要先被點一下才能出聲。

左側選單有五頁：

| 頁面 | 看什麼 | 你要做的事 |
|---|---|---|
| **床位總覽** | 每床一張卡片，顏色就是狀態；點卡片，右側看詳情（最近 15 分鐘趨勢、本次治療時間軸、這床的事件） | 紅色卡片按 **確認處理**；要到床邊處理按 **照護中**（暫停通知 10 分鐘），處理完可按 **提前恢復** |
| **事件與告警** | 這一班所有事件：告警、觀察、無法判定、照護中，可以篩選 | 未確認的告警整列淡紅，可以直接按 **確認** |
| **紀錄整理** | 治療結束的床次與自動產生的草稿 | 左邊選一床 → 看草稿 → 填「護理師補充」→（有開本地 LLM 時可按 **✦ AI 分欄**）→ 勾第 2 項 → **簽核並寫入** |
| **交班摘要** | 依本班事件整理的交班單：待處理事項（未確認告警 → 離線 → 結束時仍在告警 → 目前無法判定 → 未簽核）排最前，再列各床 | 按 **複製** 貼到交班單；有接 LLM 且所有床都停止時，可以按 **AI 改寫** |
| **報表與裝置** | 本班統計、各床連線狀態、院內網路上實際傳了什麼 | 只看，不用操作 |

- 告警超過 60 秒沒人確認，卡片會閃，提示音每 20 秒再響一次。
- 照護中的那 10 分鐘，床邊仍然照常偵測與記錄，只是不通知。
- 確認、照護中、簽核**只存在護理站**，不會回送床邊。
- 紀錄整理時可以按「編輯草稿」修改。改到事件紀錄裡沒有的數字（例如把 42 秒改成 45 秒），右側第 1 項會變紅並列出來；
  仍要簽核時會再問一次，核對結果會跟紀錄一起寫入。

---

## 4. UGen300 上的本地 LLM（選用）

不開也能用：紀錄草稿與交班摘要預設是**範本填空**，功能完整。

### 怎麼接

```bash
python scripts/nurse_station.py --llm hailo      # 用 Hailo GenAI 的 Python 介面，直接在護理站行程裡載入模型
python scripts/nurse_station.py --llm mock       # 假模型，沒有卡時排練畫面用
python scripts/nurse_station.py --llm http://localhost:8000    # 另有 hailo-ollama 伺服器時
```

`--llm hailo` 不需要另外架伺服器，也不開任何 port。模型檔預設讀 UGen Utility 下載的
`%USERPROFILE%\.cache\UGen-Utility\model\LLM\Qwen3-1.7B-Instruct.hef`，放在別處就加 `--llm-hef 路徑`。
**UGen Utility 只用來下載模型，跑 DialySight 前要把它關掉**（它開著會占住整張卡，錯誤 74）。

### 它做兩件事

| | 做什麼 | 模型寫了什麼會進紀錄 |
|---|---|---|
| **補充文字分欄**（紀錄整理頁「✦ AI 分欄」） | 護理師照平常的方式打補充；程式用標點或空白切段。用語明確的段落（「已…」「重新…」「病人說／主訴…」「…後比較…」「仍／還是…」）由規則直接歸欄，不問模型；其餘的由模型替每一段選一個欄位（病人主訴／護理處置／處置後反應／其他） | **沒有。** 一段一個請求，模型只回一個代號，欄位裡的字全部是護理師的原文；答不出代號的那一段放進「其他」，每一段都答不出就整筆不採用 |
| **兩句重點**（紀錄草稿最上面那句） | 程式把算好的事實（每筆告警的時間、持續、確認，觀察次數，無法判定分鐘數）交給模型寫成兩句 | 通過核對才採用；任何一項不過就用範本那一句 |

兩句重點的核對：每個數字都要對得回事件紀錄、每一筆告警時間都要寫到、觀察次數與無法判定分鐘數要寫到、
不能有建議用語、不能有事件紀錄沒有依據的評價（穩定、及時、未造成、未見…）、不能把輸入照抄回來。

### 一張卡怎麼分：監測優先

- **只有每一床都明確結束（收到治療結束訊號）之後，護理站才會用卡。** 「沒有影像」「離線」都不算結束。
- 還有床在監測時：紀錄草稿用範本，「AI 分欄」會回覆還有哪幾床沒結束。
- 每次請求都是 開卡 → 載入模型 → 生成 → 釋放模型 → 釋放卡，模型不常駐。
- 卡還被占著（錯誤 74）時每 5 秒再試一次，草稿最多等 60 秒、分欄最多等 30 秒，等不到就用範本／維持原文。

### 先量再上台

```bash
python scripts/try_llm.py --llm hailo      # 先關掉床邊程式與 UGen Utility
python scripts/try_llm.py --llm hailo --text "重新固定右手繃帶 病人主訴右手麻"    # 只試自己打的一句，跟按「AI 分欄」走同一條路
```

它用護理站實際會送的 prompt 與核對規則，跑 8 筆補充文字（兩種示範寫法各一輪）與 3 個場次的兩句重點，
每一筆印出模型原樣的輸出、有沒有採用、載入與生成各幾秒，結尾有一張總表，完整結果存到 `results/llm_trial/`。
**簡報上的秒數與正確率只能用這裡量到的。** 太慢就截這張總表放簡報，現場不跑。

12/17 在 UGen300 上量到的（Qwen3-1.7B，每個案例各一次，案例是我們自己寫的）：

| | 結果 | 時間 |
|---|---|---|
| 模型載入 | | 約 7.0 秒 |
| 補充文字分欄（示範放在多輪對話，正式版用這種） | 19 段對 14 段；8 筆裡 4 筆全對 | 每段 2.08 秒 |
| 補充文字分欄（示範寫在同一則訊息） | 明顯較差，不採用 | |
| 兩句重點 | 3 個場次都通過核對 | 生成 8.4～25.1 秒 |

兩句重點的內容跟交給它的事實幾乎一樣，它只是把條列寫成句子，沒有多出資訊。
核對檢查的是語言模型寫的字，不是姿態模型的判斷。

★ 還沒量的：床邊行程結束後多久放掉卡。

---

## 4b. 多床 demo（一次讀多支影片當成不同床位）

最短的指令（在 repo 資料夾的終端機裡）：

```
python demo.py                四床同時跑（用卡）。床邊畫面平常不顯示，在護理站點哪一床才跳出那一床
python demo.py single         單床 demo.mp4（用卡）
python demo.py seed           護理站另外預先放四份已結束的示範床次（Bed05～Bed08：事件、待簽核紀錄），畫面標「含示範資料」
python demo.py grid           舊的顯示方式：床邊畫面一直開著（四床拼成 2×2）
python demo.py nocard         不用卡：重播關鍵點，LLM 用假模型（single 也可以加 nocard）
```

或點兩下：

```
demo.bat            用 UGen300：4 床共用一張卡，在護理站點床位才跳出那一床的床邊畫面，護理站開本地 LLM
demo_nocard.bat     不用卡的備援：重播 results/clips 的關鍵點，LLM 用假模型
```

預設床位：Bed01 = clip1_drift、Bed02 = clip2_blanket、Bed03 = clip5_quiet、Bed04 = clip4_lowlight，四床都顯示。超過兩床時畫面拼成一個可縮放的視窗；要一床一個視窗加 `--layout windows`，不想顯示的床把 `:show` 拿掉。
要換就加參數，例如：

```bash
python scripts/launch_demo.py --beds "Bed01=demo:show,Bed02=clip5_quiet,Bed03=clip3_second_person"
python scripts/launch_demo.py --speed 2          # 兩倍速播
python scripts/launch_demo.py --llm off          # 不開本地 LLM
```

啟動前會檢查：影片與模型檔在不在、UGen Utility 有沒有關、port 8420 有沒有被占用。有問題會列出來並且不啟動。

- 一張卡一次只給一個行程，所以多床是**一個行程、每床一條管線、共用卡**（`scripts/demo_multibed.py`），
  不能開好幾個 `run_demo.py`（第二個會拿到錯誤 74）。
- 影片照自己的時間播；各自播完就送出治療結束。全部結束後床邊行程退出、卡釋放，護理站才會用 LLM。
- 視窗裡按 **Q** 全部結束、**L** 切換中英文、**N** 切換色票。
- 預設的顯示方式：護理站點床位卡片（或詳情裡的「Show bedside screen」）→ 那一床的床邊畫面跳出來；再點別床就換，
  按「Hide bedside screen」、視窗的 X、Q 或 Esc 關掉（監測照跑）。視窗拖到哪裡，下次就在哪裡出現。
  **護理站只送出一個床號，視窗是床邊主機自己在自己的螢幕上開的，影像沒有經過護理站也沒有經過網路。**
  demo 時兩邊在同一台電腦上，看起來像護理站在放影像，口頭要講清楚這是「切換看哪一床的床邊螢幕」。
- 床邊畫面與護理站預設都是英文＋亮色。護理站右上角有語言與亮度按鈕；`launch_demo.py` 每次開瀏覽器都從英文＋亮色開始。

---

## 4c. 錄 demo 影片與截圖

```
python scripts/record_demo.py test       先錄 5 秒，確認兩個螢幕都錄得到
python scripts/record_demo.py four       四床版
python scripts/record_demo.py single     單床版
python scripts/record_demo.py four grid     舊的顯示方式：床邊畫面一直開著
```

它先開始錄整個桌面（兩個螢幕一起），再自動啟動 demo；操作完回到那個視窗按 Enter 結束。
輸出在 `docs/demofile/`（不進 git）：`*_full.mp4` 是兩個螢幕並排，`*_screen1.mp4`、`*_screen2.mp4` 是左、右螢幕各一支
（同一次執行切出來的，時間對得上），`*_shots/` 是每 5 秒自動截的圖。需要 ffmpeg，找不到時會印出怎麼裝。
錄影會吃 CPU，錄的那一次的 FPS 不要當成量測數字。

---

## 5. 其他常用指令

```bash
# 左右對照影片：單一門檻 vs DialySight
python scripts/run_comparison.py --video data/clips/clip_03_gradual_drift.mp4 --out results/comparison.mp4

# 輸出一份事件紀錄（markdown）
python scripts/run_demo.py --video data/clips/clip_03_gradual_drift.mp4 --report results/clip_03_session.md

# 床邊不寫事件檔、也不送護理站
python scripts/run_demo.py --video data/clips/clip_03_gradual_drift.mp4 --show --no-sink
```

門檻、確認時間、冷卻時間在 `config/default.yaml` 的 `state_machine` 區塊。
床邊畫面預設中文；要預設英文，在 `visualize` 區塊加一行 `language: en`。

---

## 6. 檔案在哪裡

| 檔案 | 內容 |
|---|---|
| `results/events_Bed07.jsonl` | 床邊送出的每一筆事件與心跳（裡面沒有任何影像） |
| `results/nurse_station.jsonl` | 護理站收到的全部內容，加上確認、照護中的操作紀錄 |
| `results/nursing_records.jsonl` | 護理師簽核後的護理紀錄 |
| `results/*_demo.jsonl` | `--demo` 模式寫的檔案，跟正式紀錄分開 |

---

## 7. 常見問題

| 狀況 | 怎麼辦 |
|---|---|
| 瀏覽器打不開 http://localhost:8420 | 護理站沒在跑，或啟動時顯示 port 被占用：加 `--port 8421`（床邊 config 的網址也要跟著改） |
| 床邊跑了，護理站卻沒出現那一床 | 看 `run_demo.py` 結束時印的 `"sink": "http"` 區塊：`failed` 很多就是連不上，檢查網址、防火牆 |
| 告警時沒有聲音 | 左下角「提示音」要先點一次打開 |
| 紀錄整理是空的 | 床次要「結束」才會出現。影片播完或按 Q 結束床邊程式時，會送出「治療結束」訊號 |
| 想讓床邊畫面顯示英文 | 執行中按 L，或在 config 的 `visualize` 區塊加 `language: en` |
