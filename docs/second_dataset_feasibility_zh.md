# 第二個資料集可行性調查（G4）

- 日期：2026-11-28，Claude（Opus 5.5）。
- 狀態：**已完成，結論是不做**。網路調查後，Lin 同意下載最有希望的候選；檢查結果不符合第 4 節的第 2 條規則（見第 5 節），專題以 SECOM 單一資料集定稿。
- 本文件只記錄公開頁面上查得到的事實；查不到的標為「未說明」，不推測。

## 1. 為什麼要查

`docs/project_report_zh.md` 第 9 節：目前的成果適合投 workshop／short paper；要投一般期刊，最大的缺口是只有一個小型公開資料集（時序測試只有 35 片不良品），而「最能提升證據強度的一步是取得第二個有時間戳與不良標記的資料集」。

HANDOFF 第 7.0 節 Q6 原本決定這一輪不做，理由之一是「Lin 讀懂現有結果之前擴大範圍，只會更難掌握」。2026-11-28 Lin 表示要等全部完成後才讀，這個理由不再成立，所以先查可行性。

第二個資料集的特徵、製程都和 SECOM 不同，它**不是** SECOM 模型的外部驗證，而是把同一套評估流程（防洩漏、依時間切分、成本與檢查上限）套到另一份資料，看負面結果會不會重現。兩份資料的數字不能直接比較。

## 2. 條件

1. 公開、可下載，授權允許研究與發表。
2. 真實生產資料；模擬或合成資料不算（HANDOFF 第 7.1 節 Q6）。
3. 每個樣本有 pass／fail（或可依明確規則轉成 pass／fail）的標籤。
4. 樣本能排出時間順序（主要評估是依時間切分）。

## 3. 候選

| 資料集 | 產業／內容 | 授權 | 標籤 | 時間順序 | 判斷 |
| --- | --- | --- | --- | --- | --- |
| Infineon／KAI「Equipment Sensor Data from Semiconductor Frontend Production」（Zenodo，最新版 record 4322353） | 半導體前段製程，兩台設備共 56 個感測器，每片晶圓約 176 筆、約每秒一筆；25 片一個 lot | CC BY 4.0 | 每片晶圓有測試值 `response`，`class` 依門檻 0,75 分成 good／bad | 有 `timestamp` 欄，但頁面沒說是絕對日期時間還是製程內的相對時間 | **最有希望，需下載檢查**。晶圓數、bad 數、日期範圍頁面都未說明。檔案 `EquipmentDataFinal.zip`，12,622,569 bytes |
| Seagate `softsensing_data`（GitHub，已封存） | Seagate 晶圓製造（明尼蘇達、愛爾蘭工廠）；一年的製程感測資料，另有約 90 週的時間序列 | Apache 2.0 | 每個量測結果一組 pass／fail 標籤（多標籤） | 時間序列已切成 train／val／test 的 `.npy` 檔；切法是否依時間未說明 | 備案。檔案大小與下載方式 README 未說明 |
| Bosch Production Line Performance（Kaggle 2016） | 汽車零件生產線量測，不是半導體 | 規則頁面未登入讀不到，資料使用條款未確認 | `Response` = 1 表示品質檢驗不合格（依論文描述） | 有日期類特徵（依論文描述） | 備案。要先確認 Kaggle 規則是否允許比賽以外的研究與發表 |
| Eigenvector metal etch（LAM 9600） | 半導體蝕刻，129 片晶圓 | 頁面未查授權 | 21 片是刻意製造的故障 | 三次實驗，不是連續生產 | 不採用：樣本太少，故障是實驗製造的，不是生產中的 pass／fail |
| PHM 2018 Data Challenge（ion mill etch） | 半導體蝕刻設備 | 頁面未查授權 | 設備故障與剩餘壽命 | 有 | 不採用：任務是預測設備何時故障，不是晶圓 pass／fail |

## 4. 決定

先檢查 Infineon／KAI：它是唯一同時符合「半導體、真實生產、晶圓層級標籤、授權清楚」的候選，檔案也小。

下載後、看任何模型結果之前，依下列規則決定做不做（**在看資料之前寫定**）：

1. `class` 能對應到每一片晶圓。
2. 晶圓能排出時間順序：`timestamp` 是絕對日期時間，或資料說明中有明確的順序依據。
3. bad 晶圓至少 104 片（與 SECOM 相同）。少於這個數，時序測試段的不良品只會比 SECOM 更少，無法改善「不良品太少」這個主要限制。

三條都符合，才開始寫第二資料集的事前分析計畫（比照 `docs/exploratory_analysis_plan.md`：先寫規格與 config，再執行）。任何一條不符合，就停在這裡，專題以 SECOM 單一資料集定稿，並把本文件的結果寫進稿件的 Limitations。

## 5. 下載檢查結果（2026-11-28）

- 檔案：`EquipmentDataFinal.zip`（Zenodo record 4322353），12,622,569 bytes，md5 `e42942d4cf1771f4e53967d760679c88`，與 Zenodo 列出的值相同。內含 `DataSetDescription.txt`、`equipment1.csv`、`equipment2.csv`、`response.csv`，以分號分隔。
- 資料只放在暫存資料夾檢查，**沒有放進本專案**，也沒有用它訓練任何模型。
- 檢查只算筆數與欄位格式，用的是一支只讀的小腳本（pandas）。

| 規則 | 檢查結果 | 判定 |
| --- | --- | --- |
| 1. `class` 能對應到每一片晶圓 | `response.csv` 有 2,638 列，但後半段與前半段逐列相同；去掉重複後是 1,319 片晶圓（54 個 lot），每片一個標籤。`class` 與「`response` > 0.75」完全一致 | 符合 |
| 2. 晶圓能排出時間順序 | 兩個設備檔的 `timestamp` 欄只有 `timestamp_0` 到 `timestamp_175` 這 176 種值，是每片晶圓製程中的第幾筆紀錄，不是日期時間。資料說明沒有給 lot 或晶圓的先後順序；lot 編號（`lot2` 到 `lot103`，中間有缺號）是代號，沒有說明代表時間 | **不符合** |
| 3. bad 晶圓至少 104 片 | 1,319 片中 bad 264 片；`equipment1.csv` 只涵蓋其中 971 片 | 符合 |

第 2 條不符合，依第 4 節的規則停在這裡。這個資料集仍可以做隨機切分的分析，但本專題的主要評估是依時間切分，要回答的是「流程用過去的資料，能不能在未來的晶圓上省成本」；沒有時間順序的資料無法回答這個問題。

第 3 節的兩個備案（Seagate、Bosch）沒有再追：第 4 節的規則寫的是「任何一條不符合就停在這裡」，看到這份資料的結果之後才改成去試別的資料集，等於事後放寬標準。稿件第 7 節 Limitations 已補上這次調查的結果。

## 6. 來源

- Infineon／KAI：<https://zenodo.org/records/4322353>（最新版）、<https://zenodo.org/records/4282611>（第一版）、版本 API <https://zenodo.org/api/records/4282611/versions?allversions=true>
- Seagate：<https://github.com/Seagate/softsensing_data>
- Bosch：<https://www.kaggle.com/competitions/bosch-production-line-performance>；資料描述參考 <https://arxiv.org/abs/1701.00705>
- Eigenvector：<https://eigenvector.com/resources/data-sets/metal-etch-data-for-fault-detection-evaluation/>
- PHM 2018：<https://www.phmsociety.org/events/conference/phm/18/data-challenge>
