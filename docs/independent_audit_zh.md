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
