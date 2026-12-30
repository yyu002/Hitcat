# Hitcat

Hitcat 是在自己電腦上執行的動漫同人圖分類工具：辨識圖中角色，把圖片歸到已整理好的角色夾或 CP 夾。

下載或收集的同人圖通常都堆在同一個資料夾，逐張分辨角色、手動搬移很花時間。Hitcat 依照既有圖庫（以下稱為「糧倉」）的資料夾結構自動提出歸檔建議，先產生報告讓人檢查，確認後才搬檔。目前支援《原神》、《崩壞：星穹鐵道》（\`HSR\`）與《絕區零》（\`ZZZ\`）。

## 功能

- **角色辨識**：預設使用 WD Tagger SwinV2 v3 辨識角色，再透過對照表找到糧倉裡的單人夾；也可以改用 PixAI Tagger v0.9。
- **外觀比對備援**：tagger 認不出角色時，用 CCIP 和糧倉裡的參考圖比較外觀。差距越小越相似，預設門檻為 0.08。
- **歸檔規則**：綜合人物數量、人物在畫面中的佔比與檔名，決定放入單人夾、既有 CP 夾，或列為待確認。
- **預演報告**：加上 \`--dry-run\` 只計算去處並產生 HTML 報告，不移動圖片。
- **重複與不確定的圖片**：目的夾已有內容相同的檔案時會跳過；無法確定的圖片歸到來源資料夾的「待確認」，不會放進糧倉。
- **人工修正**：可用 \`--corrections\` 指定部分圖片的去處。
- **兩種操作介面**：命令列（CLI）與 Tkinter 視窗（\`gui.py\`）。
- **不需訓練**：使用現成模型，使用者的圖片不會上傳，也不會用來訓練模型。

名詞定義見 [CONTEXT.md](CONTEXT.md)。

## 截圖

以下畫面全部使用公開授權的範例圖，顯示的是範例路徑。

### 預演報告：建議歸檔

![預演報告：依 CCIP 與檔名建議歸檔](docs/images/dry-run-report.png)

### 預演報告：重複與待確認

![預演報告：重複圖片與待確認圖片](docs/images/dry-run-review.png)

### 視窗介面

![Hitcat 視窗介面](docs/images/gui.png)

可以打開 [範例報告](docs/demo/report.html)（下載專案後用瀏覽器開啟）。完整重跑方式見下方的[重跑公開範例](#重跑公開範例)。

## 流程

\`\`\`mermaid
flowchart TD
    A[尚未分類的圖片] --> B[WD Tagger SwinV2 v3 辨識角色]
    B --> C[對照表：角色標籤對應糧倉資料夾]
    C --> D{認得角色嗎？}
    D -- 是 --> F[綜合人數、佔比與檔名規則]
    D -- 否 --> E[CCIP 比對外觀，預設門檻 0.08]
    E --> F
    F --> G[單人夾 / 既有 CP 夾 / 待確認]
    G --> H[產生 HTML 預演報告，不搬檔]
    H --> I{使用者核對}
    I -- 需要調整 --> J[調整規則或加入人工修正後重新預演]
    J --> A
    I -- 確認 --> K[執行正式分類並搬移檔案]
\`\`\`

## 技術棧

| 類別 | 使用技術 |
| --- | --- |
| 程式語言 | Python 3.12 |
| 角色辨識 | WD Tagger SwinV2 v3（預設）、PixAI Tagger v0.9（選用） |
| 外觀比對 | CCIP（透過 dghs-imgutils） |
| 本機推論 | ONNX Runtime；Windows 使用 DirectML，其他情況使用 CPU。開發環境為 AMD RX 5700 XT |
| 模型下載 | huggingface_hub，以及 dghs-imgutils 使用的模型快取 |
| 影像處理 | Pillow、NumPy（dghs-imgutils 需要 \`numpy<2\`） |
| 介面 | argparse CLI、Tkinter |
| 測試 | pytest |

## 安裝

以下以 Windows PowerShell 為例，請在專案根目錄執行。需要 Python 3.12（含 Tkinter）。

\`\`\`powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
\`\`\`

Windows 會安裝 \`onnxruntime-directml\`，其他系統會安裝 CPU 版 \`onnxruntime\`。本文件的指令都直接使用專案內的 \`.venv\Scripts\python.exe\`，不需要另外啟用虛擬環境。非 Windows 系統請改用 \`.venv/bin/python\`。

第一次分類時需要連網，從 Hugging Face 下載公開模型；之後使用本機快取。

## 使用方式

### 1. 準備糧倉與設定

糧倉是已經分好角色的圖庫。建議結構如下：

\`\`\`text
D:/hitcat-demo/genshin/
├─ solo/
│  ├─ regionB/
│  │  └─ charB/
│  └─ regionC/
│     └─ charE/
└─ charB+charE/
\`\`\`

複製範例設定，並把裡面的路徑改成自己的資料夾。路徑必須已經存在；用不到的作品可以整行刪掉。

\`\`\`powershell
Copy-Item configs\series_roots.example.json configs\series_roots.json
\`\`\`

其他設定都是選用的，需要時再複製並編輯：

| 範例檔 | 複製成 | 用途 |
| --- | --- | --- |
| \`configs/series_roots.example.json\` | \`configs/series_roots.json\` | 各作品糧倉的位置（必要） |
| \`configs/folder_rules.example.json\` | \`configs/folder_rules.json\` | 特殊資料夾結構，以及手動指定角色標籤 |
| \`configs/routing_rules.example.json\` | \`configs/routing_rules.json\` | 同一角色的別名、自動建立新資料夾的名冊等 |
| \`configs/filename_aliases.example.json\` | \`configs/filename_aliases.json\` | 從檔名辨識角色時使用的別名 |

JSON 請存成 UTF-8，路徑建議使用 \`/\`。這些實際設定檔已列入 \`.gitignore\`，不會上傳到 GitHub。

### 2. 建立索引與對照表

\`\`\`powershell
.\.venv\Scripts\python.exe scripts\build_dataset.py --series-roots configs\series_roots.json --output datasets
.\.venv\Scripts\python.exe scripts\build_tag_map.py --series-roots configs\series_roots.json --index-dir datasets
\`\`\`

第一個指令掃描糧倉資料夾；第二個指令從每個單人夾抽幾張圖，建立「角色標籤 → 單人夾」的對照表。兩步都不會訓練模型，也不會搬移圖片。

### 3. 用 CLI 預演

\`\`\`powershell
.\.venv\Scripts\python.exe -m hitcat pretrained --source D:\incoming --series-roots configs\series_roots.json --index-dir datasets --log-dir reports\batch1-preview --dry-run
\`\`\`

執行後用瀏覽器打開 \`reports\batch1-preview\分類預覽.html\`，核對每張圖的建議去處與判斷原因。沒有指定 \`--log-dir\` 時，日誌和報告會寫在來源資料夾。程式會記錄已處理的檔案；要對同一批圖片重新預演，請換一個新的 \`--log-dir\`。

### 4. 確認後正式分類

\`\`\`powershell
.\.venv\Scripts\python.exe -m hitcat pretrained --source D:\incoming --series-roots configs\series_roots.json --index-dir datasets --log-dir reports\batch1-final
\`\`\`

**沒有加 \`--dry-run\` 就會實際移動檔案。** 正式執行會重新判斷，並在指定目錄產生 \`分類報告.html\`。待確認的圖片會移到來源資料夾底下的 \`待確認\`。

### 常用參數

| 參數 | 說明 | 預設值 |
| --- | --- | --- |
| \`--source\` | 尚未分類的圖片資料夾（必要） | 無 |
| \`--series-roots\` | 各作品糧倉路徑的 JSON（必要） | 無 |
| \`--index-dir\` | 索引與對照表目錄 | \`datasets\` |
| \`--dry-run\` | 只產生預演報告，不搬檔 | 關閉 |
| \`--log-dir\` | 日誌與報告的輸出目錄 | 來源資料夾 |
| \`--character-threshold\` | 角色標籤的判定門檻 | \`0.45\` |
| \`--model\` | 使用的角色模型；可指定 \`pixai-v0.9\` | \`SwinV2_v3\` |
| \`--no-ccip\` | 關閉外觀比對，只使用 tagger 與其他規則 | 關閉 |
| \`--ccip-threshold\` | CCIP 差距門檻，越小越嚴格 | \`0.08\` |
| \`--ccip-refs\` | 每個角色抽取的參考圖數量 | \`10\` |
| \`--ccip-series\` | CCIP 要比對的作品：\`原神\`、\`星鐵\`、\`絕區零\`、\`all\`，可用逗號分隔 | \`all\` |
| \`--top-level-only\` | 只處理來源資料夾最上層的圖片 | 包含子資料夾 |
| \`--rules\` | 歸檔規則 JSON；檔案不存在就不使用 | \`configs/routing_rules.json\` |
| \`--filename-aliases\` | 檔名別名 JSON | \`--rules\` 同一目錄的 \`filename_aliases.json\` |
| \`--corrections\` | 人工修正清單 JSON | 無 |
| \`--no-path-rules\` | 關閉依路徑判斷作品的規則 | 關閉 |
| \`--no-auto-split\` | 關閉多人設定圖的自動分割 | 關閉 |
| \`--no-filename-rule\` | 關閉從檔名辨識角色 | 關閉 |
| \`--no-minor-figure-rule\` | 關閉依主角與配角面積歸檔的規則 | 關閉 |
| \`--no-dominant-rule\` | 面積規則只使用舊版 | 關閉 |
| \`--no-top-cp-rule\` | 關閉第一層 CP 夾優先與尋找搭檔的規則 | 關閉 |

完整說明可執行：

\`\`\`powershell
.\.venv\Scripts\python.exe -m hitcat pretrained --help
\`\`\`

從既有日誌重新產生報告：

\`\`\`powershell
.\.venv\Scripts\python.exe scripts\report_from_log.py --log reports\batch1-preview\classification_dryrun_log.json
\`\`\`

另外保留了舊版 \`python -m hitcat classify\`（需要 \`--source\`、\`--dest\`、\`--models\`），使用早期自行訓練的模型，沒有預演功能。一般請使用 \`pretrained\`。

### 5. 使用視窗介面

\`\`\`powershell
.\.venv\Scripts\python.exe gui.py
\`\`\`

1. 先依前面的步驟建立索引與對照表。
2. 選擇尚未分類的來源資料夾、\`series_roots.json\`，以及索引目錄。
3. 按「開始分類」。需要中斷時按「停止」，程式會處理完目前這張圖後停止。

**視窗介面沒有預演模式，按下「開始分類」會直接移動檔案。** 請先用 CLI 預演並核對。視窗使用預設分類參數，不會載入 \`configs/routing_rules.json\`。視窗內的提示文字仍寫著舊的 \`py -3.13\`，請以本頁的 Python 3.12 虛擬環境指令為準。

### 重跑公開範例

\`docs/demo/\` 內有公開範例圖、輸入圖片和小型範例糧倉。目前程式只接受既有的作品代碼，因此這個範例借用 \`原神\` 作為糧倉代碼，裡面放的是 Wikimedia 的動漫風格角色。

\`\`\`powershell
.\.venv\Scripts\python.exe scripts\build_dataset.py --series-roots docs\demo\configs\series_roots.json --output docs\demo\index --folder-rules docs\demo\configs\folder_rules.json --min-images-warn 1
.\.venv\Scripts\python.exe scripts\build_tag_map.py --series-roots docs\demo\configs\series_roots.json --index-dir docs\demo\index --series 原神
.\.venv\Scripts\python.exe -m hitcat pretrained --source docs\demo\incoming --series-roots docs\demo\configs\series_roots.json --index-dir docs\demo\index --rules docs\demo\configs\routing_rules.json --log-dir reports\demo --dry-run
\`\`\`

這些範例角色不在 WD Tagger 的辨識範圍內，所以這個示範主要呈現 CCIP 備援、檔名判斷、重複檢查與待確認。

## 執行測試

\`\`\`powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q tests
\`\`\`

請指定 \`tests\`，避免收到專案內其他備份資料夾的舊測試。開發者本機保留私人資料時，144 個測試全部通過。公開版不含私人索引、設定與依賴私人圖庫的本機測試。在公開版上執行時，115 個測試通過，1 個因為沒有設定多人 Q 版群像資料夾而略過。

## 設計決策

- [ADR-0001：用本機 SwinV2 兩段模型取代 Gemini](docs/adr/0001-local-swinv2-instead-of-gemini.md)：早期決定改成本機辨識，當時採用自行訓練的模型。
- [ADR-0002：用現成角色 tagger，不拿糧倉圖 fine-tune](docs/adr/0002-pretrained-tagger-no-finetune.md)：目前採用的做法，取代 ADR-0001 的自行訓練流程。
- [CONTEXT.md](CONTEXT.md)：專案使用的名詞，例如糧倉、單人、CP、出演與待確認。

早期自行訓練流程的腳本不包含在這個公開版本中。目前的使用方式是現成角色模型，不需要自行訓練。

## 實際成果

以下數字來自作者自己的圖庫與批次整理紀錄：

| 項目 | 結果 |
| --- | --- |
| 第三批正式搬移 | 搬移 502 張，失敗 0 張 |
| 第 2～4 批預演 | A 級準確率 98.5%；加入 CCIP 交叉檢查後，A 級為 237/240（98.8%） |
| CCIP 原神離線測試 | 117 題，top-1 準確率 87%；門檻 0.08 時自動歸檔 65 張，準確率 97% |
| 加入檔名輔助與佔比規則 | 放對的圖片從 389 張增加到 455 張；待確認從 202 張減少到 132 張 |
| Tagger 從 v2 換到 v3 | 認得的原神角色從 45 個增加到 70 個 |

## 如何與 AI 協作開發

這個專案由作者與 AI 助理協作完成：

1. **先釐清規格與名詞**：動手修改前，先和 AI 助理確認分類規則，並把共用名詞記在 [CONTEXT.md](CONTEXT.md)。
2. **用 ADR 記錄決策**：重要的技術選擇與改變原因寫在 [docs/adr](docs/adr/)，之後可以回頭查當時為什麼這樣決定。
3. **每批先預演、由本人核對**：每批圖片先產生 HTML 報告，作者逐一確認後才同意搬檔，並把發現的錯誤回饋給 AI 助理修正。
4. **用測試守住規則**：把確認過的分類規則寫成自動測試，每次修改後執行，避免改壞原本正確的行為。
5. **圖片留在本機**：整個分類流程在本機執行，圖片不上傳，也不拿來訓練。

## 隱私說明

- 預設流程只在本機讀取圖片並進行推論，不會上傳圖片，也不會更新模型權重。
- 連網主要用於安裝套件，以及第一次下載公開模型。
- 本機的設定、索引（\`datasets/\`）、評估資料、審核紀錄、備份與分類日誌都已由 \`.gitignore\` 排除。產生的報告可能包含本機路徑，分享前請自行檢查。
- 早期版本曾設計將資料上傳到 Colab 訓練，該流程已被 ADR-0002 取代，相關舊腳本不包含在這個公開版本中。

## 範例圖來源與授權

截圖與 \`docs/demo/\` 使用的圖片都來自 Wikimedia Commons，沒有使用作者的私人圖片。原始圖片已轉成 PNG，透明背景填為白色；部分圖片有縮小。這些圖片、由它們組成的截圖，以及 \`docs/demo/\` 內的衍生圖片，仍依各原始授權提供。

| 本機檔案 | 來源 | 作者 | 授權 |
| --- | --- | --- | --- |
| \`docs/demo/samples/wikipe_tan.png\` | [Wikipe-tan full length.svg](https://commons.wikimedia.org/wiki/File:Wikipe-tan_full_length.svg) | Kasuga；向量重繪：Editor at Large | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |
| \`docs/demo/samples/wikipe_tan_2.png\` | [Wikipe-tan full length (reversed).svg](https://commons.wikimedia.org/wiki/File:Wikipe-tan_full_length_(reversed).svg) | Kasuga；Editor at Large；Perhelion | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |
| \`docs/demo/samples/commons_tan.png\` | [Commons-tan.png](https://commons.wikimedia.org/wiki/File:Commons-tan.png) | Kasuga | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |
| \`docs/demo/samples/commons_tan_2.png\` | [Commons-tan X.png](https://commons.wikimedia.org/wiki/File:Commons-tan_X.png) | Kasuga；編輯：Xzit | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |
| \`docs/demo/samples/wiki_sisters.png\` | [Wiki-sisters.png](https://commons.wikimedia.org/wiki/File:Wiki-sisters.png) | Kasuga；Zscout370 修改移除標誌 | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |
| \`docs/demo/samples/gray_cyan_hair.png\` | [Gray cyan hair anime girl.png](https://commons.wikimedia.org/wiki/File:Gray_cyan_hair_anime_girl.png) | Ao hoshi 03 | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |

來源資料也記錄在 [docs/demo/samples/SOURCES.json](docs/demo/samples/SOURCES.json)。

## 授權

本專案的程式碼以 [MIT License](LICENSE) 授權，著作權人為 yyu002，年份 2026。

範例圖、由範例圖組成的截圖，以及 `docs/demo/` 內的衍生圖片，不適用 MIT，仍依上一節列出的 CC BY-SA 3.0 或 CC BY-SA 4.0 提供。
