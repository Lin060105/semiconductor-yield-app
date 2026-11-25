# G1 獨立重算與 G2 防洩漏稽核（2026-11-17，Claude / Fable 5.2）

狀態：**G1 完成；G2 完成測試檔閱讀與主要發現，剩餘的逐步驟資料流稽核改寫成可執行的測試規格（本檔最後一節 A1–A5），交給 Opus 5.5 執行。**

## G1 獨立重算

- 腳本：`scripts/independent_recompute_v3.py`。只用標準函式庫、NumPy、SciPy，不 import `experiments/` 的任何程式；只讀不寫。
- 執行：`python -B scripts/independent_recompute_v3.py <專案根目錄>`。本次對 `..\AutoML_Semiconductor_Yield_forCodex` 執行，環境是系統的 Python 3.14 / NumPy 2.5.3 / SciPy 1.18.1（不是專案的 3.9 環境）。

### 結果【確認】

1. 由原始標籤檔獨立重建時間順序後，四個時序視窗的 train／validation／test 位置與宣稱一致：test 位於排序後第 800–999、1000–1199、1200–1399、1400–1566 筆；每窗「train 最晚時間 < validation 最早時間、validation 最晚時間 < test 最早時間」都成立；訓練筆數、訓練與驗證的不良數、訓練盛行率都吻合。
2. 767 筆時序預測與 3,134 筆 nested 預測的 `y_true`、時間戳都與原始檔相符；`y_pred` 都等於「分數 ≥ 門檻」；時序預測沒有重複列；nested 每個角色恰好評估每一列一次。
3. 逐窗與逐 fold 的 TP／FP／FN、成本、review rate、AP、ROC-AUC、Brier、log loss、baseline 值全部重現（相對誤差 1e-9 內）。
4. 時序推論：三個 endpoint 的效果、p 值、Holm 校正值全部重現；cost 與 Brier 的信賴區間重現。
5. Nested 推論：五個 endpoint 的效果、信賴區間、p 值、Holm 校正值全部重現。

### 唯一的不一致

- log loss 信賴區間上界：重算 0.152179，結果檔 0.152167（差 1.2e-5，不影響任何結論）。
- 【確認】test 列中有 14 組、共 29 列時間戳相同；我改變這些同時間列的先後順序時，這個上界會跟著變（0.152179 ↔ 0.152183）。
- 【推測】原因是 `experiments/temporal_protocol.py:486-497` 以 `sort_values("timestamp")` 排序，pandas 預設排序對同值不保證穩定，同時間列的順序因此不固定。建議修法：改成 `sort_values(["timestamp", "source_row_id"], kind="mergesort")`，讓推論可逐位重現。這是程式改動，屬 Opus 的 T6 範圍，且不得回改正式結果。

### 額外資訊（正式輸出沒有的）

- Primary 信賴區間對亂數種子的敏感度：換 5 個種子，下界 -100.6 到 -118.6、上界 474.6 到 492.8、p 值 0.320 到 0.342。結論不變。
- Nested 若不做相依修正，cost 的 p 值會是 0.083（修正後 0.199）。修正確實讓結論更保守。

## G2 防洩漏稽核（已確認的發現）

1. **【確認，重要】一個測試名不符實。** `tests/test_temporal_protocol.py` 的 `test_future_test_labels_cannot_change_locked_temporal_selection` 建立了 `changed_future_y` 卻從未傳入任何函式；它用完全相同的輸入呼叫 `select_window_procedure` 兩次，只驗證了「結果可重現」，沒有驗證「未來標籤不影響選擇」。
   - 實際風險低：`select_window_procedure` 的參數本來就不含 test 資料，G1 第 1 點也從原始檔獨立確認了時間順序。
   - 建議修法：改在 `evaluate_temporal_window` 層級測試（它才拿得到完整的 `X`、`y`）：翻轉 test 段的標籤與特徵後，`selection_rows` 與 `selected_threshold` 必須不變。
2. **【確認】nested 的對應測試只翻轉 test 標籤，沒有改 test 特徵。** `tests/test_nested_protocol.py` 的 `test_outer_test_label_changes_cannot_change_locked_selection` 是有效的標籤層級測試，但擋不住「前處理偷看 test 特徵」這一類洩漏。建議補一個改動 test 特徵的版本。
3. **【確認】research v2 的「最佳模型」是用 test 成本選的。** `experiments/research_runner.py:339-343` 以 test 的 `cost_score_mean` 排序 32 種組合後取第一名。因此 v2 的 recall 0.790、cost 1156.0 帶有挑選造成的樂觀偏差。v3 稿件已不使用這些數字，但 `AGENTS.md`、`docs/project_tutorial.md` 仍引用，T3 修文件時要加註。
4. **【推測】v2 的門檻格點下界可能常被選中。** 格點是 0.05 到 0.95，最佳組合的平均門檻是 0.075，表示多數 seed 選到 0.05 或 0.10。未逐 seed 查證。

## 交給 Opus 5.5 的工作（T6 的一部分，編號 A1–A5）

G2 剩下的部分改用「可執行的測試」完成，比人工讀程式列表更可靠，所以交給 Opus。全部在 `CLAUDE` 副本內做，不動 `CODEX`，不改任何含 `output_manifest.json` 的結果目錄。

### A1 修正名不符實的時序洩漏測試

- 檔案：`tests/test_temporal_protocol.py` 的 `test_future_test_labels_cannot_change_locked_temporal_selection`。
- 做法：改為呼叫 `evaluate_temporal_window`（先讀它的簽名與回傳值，以實際程式為準）。用同一個小型合成資料跑兩次：第二次把 test 段的標籤全部翻轉、特徵全部加上大偏移（例如 +1000）。
- 通過條件：兩次的選模紀錄（`selection_rows` 或同等內容）與 `selected_threshold` 完全相同；test 段的指標可以不同。
- 完成後這個測試必須真的用到被改動的資料；若變數建立後沒被傳入任何函式，就是沒修好。

### A2 補 nested 的「test 特徵」洩漏測試

- 檔案：`tests/test_nested_protocol.py`，仿照既有的 `test_outer_test_label_changes_cannot_change_locked_selection` 新增一個測試。
- 做法：只改 outer test 列的特徵（加大偏移、或把其中幾欄設成 NaN），標籤不變。
- 通過條件：inner 選模結果、選到的門檻、以及 train 上 fit 出來的前處理參數（填補值、縮放的平均與標準差、被刪掉的欄位清單）都不變。

### A3 前處理的 fit 範圍測試

- 檔案：`tests/` 內新增或擴充 `data_pipeline.py` 對應的測試檔。
- 做法：對 `experiments/data_pipeline.py` 裡每個會「學參數」的步驟（缺值欄位篩選、常數欄位移除、填補、縮放，以及其他實際存在的步驟，以程式為準）各寫一個斷言：以 train 子集 fit 之後，把 train 以外的列改成極端值再 fit 一次，學到的參數必須相同。
- 順便產出一張對照表，補在本檔最後：每個 fit／transform 呼叫的 `檔案:行號`、fit 用的資料段、transform 用的資料段、對應的測試名稱。三個檔都要列：`data_pipeline.py`、`nested_protocol.py`、`temporal_protocol.py`。任何「fit 用到 train 以外資料」的地方都記為發現，**先回報、不要自行修改正式流程**。

### A4 同時間列的排序穩定化

- 檔案：`experiments/temporal_protocol.py:486-497`（行號以實際為準，找 `sort_values("timestamp")`）。
- 做法：改成 `sort_values(["timestamp", "source_row_id"], kind="mergesort")`。若該處沒有 `source_row_id` 欄位，用實際的原始列編號欄位。全專案搜尋其他只以 `timestamp` 排序的地方一併檢查（切窗用的排序尤其重要）。
- 補測試：把輸入列的順序打亂後，推論輸出必須逐位相同。
- 注意：修改後重跑的信賴區間可能與 `temporal_formal` 在小數第 5 位有差異，這是預期的；結果寫到新目錄，不回改 `temporal_formal`。

### A5 驗證

- 在 3.9 環境跑 `python -m pytest tests/ -q` 與 `python -m flake8 experiments --count --statistics`，全過才算完成。
- 用 `python -B scripts/independent_recompute_v3.py .` 對 `CLAUDE` 副本重跑一次，確認 3.9 環境下的重算結果與本檔「結果」一節相同（本次是在 Python 3.14 跑的）。
- A1–A3 若有任何一個新測試失敗，代表找到真的洩漏：停下來，把失敗訊息與涉及的程式位置寫進 `HANDOFF.md` 第 4 節，交回 Fable 5.2 判讀，不要為了讓測試通過而放寬斷言。

### 文件方面（併入 T3）

- `AGENTS.md`、`docs/project_tutorial.md` 引用 v2 的 recall 0.790、cost 1156.0 時加註：該組合是依 test 成本從 32 種組合中挑出的，數字偏樂觀，不可當作預期表現。
- 上面第 4 點（v2 門檻格點下界）請逐 seed 查 v2 結果 CSV 的門檻欄位，把「10 個 seed 中有幾個選到 0.05」寫回本檔；只讀不改。

#### T3 執行結果（2026-11-26，Opus 5.5）

- 【確認】v2 門檻格點下界：`results/research_v2/experiment_results.csv` 中 `random_forest + class_weight` 的 10 個 seed，有 **5 個**選到 0.05（seed 7、13、42、123、202），另外 5 個選到 0.10；平均 0.075 與 `best_model_summary.csv` 一致。全部 320 次執行中有 153 次選到 0.05。格點由 `config_research_v2.yaml` 設為 0.05 到 0.95、間隔 0.05，所以約一半的執行碰到格點下界。第 4 點的【推測】因此成立。
- 【確認】v2 的最佳組合由 `experiments/research_runner.py:339` 依 `cost_score_mean`（`experiment_results.csv` 的 test 指標）排序取得。已在 `AGENTS.md`、`docs/project_tutorial.md`、`docs/research_progress_report_zh.md`、`docs/reproducibility.md` 引用 v2 數字處加註。

## A1–A5 執行結果（2026-11-26，Opus 5.5）

結論：**A1–A3 的新測試全部通過，沒有找到洩漏。** 為了確認這些測試真的抓得到洩漏，另外做了 mutation 檢查：暫時把 test 列混進訓練段或前處理的 fit，五個測試（A1、A2、A3 holdout、A3 temporal、E3 打亂後的 A1）都以斷言失敗，還原後再次通過。所以「通過」不是因為測試沒測到東西。

| 編號 | 測試（檔案::名稱） | 做法 | 結果 |
| --- | --- | --- | --- |
| A1 | `tests/test_temporal_protocol.py::test_future_test_labels_cannot_change_locked_temporal_selection` | 改呼叫 `evaluate_temporal_window`；第二次執行把 test 段標籤全部翻轉、特徵全部 +1000，並斷言被改的資料確實只在 test 段 | 選模紀錄（整張 `selection_rows`）、選到的門檻與候選完全相同；test 段的 fail 數不同 |
| A2 | `tests/test_nested_protocol.py::test_outer_test_feature_changes_cannot_change_locked_selection` | 只改 outer test 列的特徵（+1000，5 列設 NaN），標籤不變；攔截每一次前處理 fit | inner trace、選模、門檻、每次 fit 學到的參數（刪除欄、填補值、選到的特徵、縮放平均與標準差）都相同；最大 fit 列數等於 outer train 列數 |
| A3 | `tests/test_preprocessing_fit_scope.py`（2 個）、`tests/test_temporal_protocol.py::test_window_preprocessing_is_fit_on_training_rows_only` | train 以外的列改成會移動每個參數的極端值（全空欄補值、常數欄改成遞增、加 NaN、極大值） | 全空欄篩選、常數欄篩選、中位數填補、ANOVA F 選特徵（含 F 分數）、標準化的參數全部相同 |
| A4 | `tests/test_temporal_protocol.py::test_temporal_inference_orders_timestamp_ties_by_source_row_id` | `experiments/temporal_protocol.py` 的推論排序改為 `sort_values(["timestamp", "source_row_id"], kind="mergesort")`；測試打亂輸入列順序，並依文件定義的順序獨立重算 primary | 輸出逐位相同；primary 的效果、CI、p 值與獨立重算完全相同 |
| A5 | `pytest tests/ -q`、`flake8 experiments` | 3.9 環境 | 65 passed、flake8 0；`independent_recompute_v3.py` 在 3.9 下的結果與 G1（3.14）相同 |

### A4 的影響（已確認）

- 全專案只有 `temporal_protocol.py` 推論那一處只用 `timestamp` 排序；切窗前的排序（`run()` 內 `np.argsort(..., kind="mergesort")`）本來就是穩定排序，同時間列依原始列號排列，不受影響。
- 舊程式其實每次執行結果都一樣（groupby 之後的輸入順序固定，quicksort 對相同輸入的結果也固定；T5 的 clean rerun 得到逐位相同的 `statistical_inference.csv` 可佐證），問題在於同時間列的順序沒有被定義，取決於排序演算法的內部行為。
- 用修正後的程式對 `temporal_formal` 的預測重算：只有 log loss 信賴區間上界改變（0.152167 → 0.152179，差 1.21e-5），新值與 G1 的獨立重算值 0.15217886691703392 完全一致；primary 與 Brier 的所有數字不變（差異 < 1e-16）。`temporal_formal` 沒有被修改。

### A3 對照表：每個 fit／transform 呼叫

「fit 資料段」指該次 fit 實際收到的列；行號以 2026-11-26 的程式為準。

| 位置 | 呼叫 | fit 用的資料段 | transform／預測用的資料段 | 對應測試 |
| --- | --- | --- | --- | --- |
| `experiments/data_pipeline.py:56-61` | 全空欄、常數欄篩選（`_fit_filter_columns`） | 傳入 `fit_transform` 的列 | 同一個前處理器之後 `transform` 的任何列 | A3 |
| `experiments/data_pipeline.py:73` | 中位數填補 `imputer.fit_transform` | 同上 | 同上（`:91`） | A3 |
| `experiments/data_pipeline.py:79` | ANOVA F 選特徵 `selector.fit_transform` | 同上（使用該段標籤） | 同上（`:92`） | A3 |
| `experiments/data_pipeline.py:85` | 標準化 `scaler.fit_transform` | 同上 | 同上（`:93`） | A3 |
| `experiments/data_pipeline.py:248-250` | v2 holdout 前處理 | train split | validation、test split | A3 holdout |
| `experiments/modeling.py:181,183` | SMOTE／ADASYN `fit_resample` | 呼叫端傳入的已前處理訓練資料 | 不適用（只產生訓練樣本） | 由呼叫端保證（見下兩列） |
| `experiments/nested_protocol.py:244,259` | `_fit_base_candidate`：前處理 fit、重抽樣、模型 fit | 呼叫端傳入的 `X_train` | — | A2、A3 temporal |
| `experiments/nested_protocol.py:295-307` | inner OOF 校準：fold 前處理與模型、`ScoreCalibrator.fit` | 訓練段內的 fold fit 列；校準器用訓練段的 OOF 分數 | 該 fold 的 holdout 列（訓練段內） | A2、A3 temporal、`test_temporal_calibration_uses_training_only_inner_oof_predictions` |
| `experiments/nested_protocol.py:310` | 最終模型 fit | 整個訓練段 | — | A2、A3 temporal |
| `experiments/nested_protocol.py:415-422` | inner CV 選模 | outer train 的 inner fit 列 | outer train 的 inner validation 列 | A2、`test_outer_test_label_changes_cannot_change_locked_selection` |
| `experiments/nested_protocol.py:558-565` | outer 最終 fit 與評估 | outer train | outer test | A2 |
| `experiments/temporal_protocol.py:155,188-196` | 每窗每個候選的 fit 與 validation 打分 | 該窗 train 段 | 該窗 validation 段 | A1、A3 temporal |
| `experiments/temporal_protocol.py:300` | 選定程序在 test 段打分 | （沿用 train 段 fit 的模型） | 該窗 test 段 | A1 |
| `experiments/temporal_protocol.py:655` | 特徵漂移（PSI、缺值率差、SMD），描述用，不進模型 | 參考段為 train | validation、test 段 | 不適用（不影響選模） |
| `experiments/research_runner.py:158,217` | v2 的 sigmoid 校準（僅用來報 test Brier） | validation split | test split | 不適用（不影響選模；只影響 v2 的一個描述性欄位） |
| `experiments/research_runner.py:181` | v2 模型 fit | train split（重抽樣後） | validation、test split | A3 holdout（前處理部分） |

沒有任何一處的 fit 用到訓練段以外的資料，因此沒有需要回報給 Fable 判讀的發現。
