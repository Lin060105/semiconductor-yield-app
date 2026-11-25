# T5 Clean-tag 重跑比對（2026-11-26，Opus 5.5）

目的：兩個 v3 正式結果當初都記錄 `git_dirty=true`（程式還沒 commit）。這次在乾淨的 commit 上用相同設定重跑，確認數字可以由已版本控制的程式重現。既有的 `temporal_formal/`、`formal/` 沒有被修改。

- 設定：`config_temporal_formal_clean.yaml`、`config_formal_clean.yaml`，與原設定只差 `outputs.results_dir`；載入後與兩個正式目錄的 `resolved_config.yaml` 逐鍵比對，除了輸出目錄外完全相同。
- 環境：同一台機器、同一份 hashed lock（CPython 3.9.25）。
- 比對工具：`scripts/compare_result_dirs.py`（逐檔比對欄位、列數、數值的最大絕對差；相等的 inf 視為相同）。

## 1. Temporal primary：`temporal_formal` vs `temporal_formal_clean`

- 新目錄 validator 通過：`file_count` 14、`git_dirty=false`、`git_sha` 97881b8。
- **與研究結論有關的數字全部相同**：每窗選到的程序與門檻、TP／FP／FN、成本、review rate、AP、Brier、log loss，以及 `statistical_inference.csv`（primary 與兩個 secondary 的效果、CI、p 值，逐位元相同）。

| 檔案 | 結果 | 差異 |
| --- | --- | --- |
| `statistical_inference.csv` | 逐位元相同 | — |
| `capacity_utility_curve.png`、`cost_threshold_sensitivity.csv`、`feature_drift.csv`、`sensitivity_analysis.csv`、`window_summary.csv` | 逐位元相同 | — |
| `temporal_test_predictions.csv` | 數值差異極小 | `fail_score` 16 列，最大差 1.11e-16（窗 1 的 RF 1 列、窗 2 的 RF 15 列）；`y_pred`、`y_true` 全同 |
| `validation_selection.csv` | 數值差異極小 | 未被選中的兩個 RF 候選的 `validation_threshold` 差 ≤ 9.71e-17；`selected` 全同 |
| `capacity_utility_curve.csv` | 數值差異極小 | 1 列 `score_cutoff` 差 9.71e-17 |
| `temporal_test_metrics.csv` | 數值差異很小 | 只有窗 1（RF + class_weight + sigmoid）的 `calibration_intercept` 差 1.1e-5、`calibration_slope` 差 4.7e-6 |
| `aggregate_metrics.csv` | 數值差異很小 | 上面兩個校準指標的平均、標準差、最大值（≤ 1.1e-5） |
| `run_metadata.csv`、`run_provenance.json`、`resolved_config.yaml`、`output_manifest.json` | 預期不同 | git SHA、`git_dirty`（true → false）、設定雜湊（因輸出目錄不同）、執行時間 |

### 差異的原因（已確認）

- 所有數值差異都只出現在 random forest 的分數上。scikit-learn 1.2.2 的 `RandomForestClassifier.predict_proba` 在 `n_jobs=-1` 時用多執行緒把每棵樹的機率加總，加總順序取決於哪條執行緒先完成（`sklearn/ensemble/_forest.py` 的 `_accumulate_prediction` 搭配 `threading.Lock`）。浮點數加法的順序不同，結果會差到最後一位（約 1e-16）。
- 窗 1 的 `calibration_intercept`／`calibration_slope` 是在 test 分數上再擬合一次 logistic 迴歸得到的描述性指標；該窗校準後的分數擠在 0.068–0.126 的窄範圍內，1e-16 的輸入差異經迭代求解放大到約 1e-5。它們不參與選模、門檻或推論。
- 結論：**temporal 正式結果可以由已 commit 的程式重現**；剩下的差異屬於多執行緒浮點運算，不影響任何決策或報告數字（稿件與中文報告都沒有引用 calibration intercept／slope 的數值；`docs/research_v3_metrics_inference_audit_zh.md` 也把它們列為不穩定的描述性指標）。

## 2. Nested secondary：`formal` vs `formal_clean`

- 新目錄 validator 通過：`file_count` 10、`git_dirty=false`、`git_sha` ba66933。執行約 5.5 小時（原本 2 小時；期間同一台機器還在跑測試與 smoke，CPU 被分走）。
- **primary 與 4 個 secondary endpoint 完全相同**：cost per sample 效果 -0.446216、CI [-1.252, 0.360]、p 0.1991；average precision、recall、Brier skill、log loss 的效果、CI、raw p、Holm p 也都相同。五個 outer fold 選到的候選與門檻、每個 fold 的 TP／FP／FN、成本、AP、recall、Brier、log loss 都相同。

| 檔案 | 結果 | 差異 |
| --- | --- | --- |
| `model_strategy_compatibility.csv` | 逐位元相同 | — |
| `outer_test_predictions.csv` | 數值差異極小 | `fail_score` 41 列、`selected_threshold` 314 列（同一個 fold 的同一個門檻），最大差 1.11e-16；`y_pred` 全同 |
| `outer_fold_selections.csv` | 數值差異極小 | 1 列 `selected_threshold` 差 1.11e-16；`candidate_id` 全同 |
| `inner_selection_trace.csv` | 數值差異極小＋2 欄 NaN 位置不同 | 門檻、Brier skill、log loss 差 ≤ 2.2e-16；`inner_oof_calibration_intercept`／`slope` 有列從數值變 NaN 或反之（這兩欄不參與排名） |
| `outer_test_metrics.csv` | 1 列的 2 欄不同 | fold 0 選定程序（RF、不重抽樣、全部特徵、sigmoid）的 `calibration_intercept`／`calibration_slope`：正式 24.98／10.57，clean 為 NaN；其餘欄位相同（門檻差 1.11e-16） |
| `aggregate_metrics.csv`、`statistical_inference.csv` | 2 個 exploratory 列不同 | `calibration_intercept`：n 5 → 4，效果 6.491 → 1.425；`calibration_slope`：n 5 → 4，效果 2.681 → 0.773。這兩列是描述性指標，沒有 CI 與 p 值 |
| `run_metadata.csv`、`run_provenance.json`、`resolved_config.yaml`、`output_manifest.json` | 預期不同 | git SHA、`git_dirty`（true → false）、設定雜湊（輸出目錄不同）、執行時間 |

### 差異的原因（已確認）

- 分數的 1e-16 差異與 temporal 相同：RF 與梯度提升模型用多執行緒加總，加總順序不固定。
- calibration intercept／slope 由 `experiments/metrics.py` 的 `calibration_intercept_slope` 以 BFGS 擬合；`result.success` 為 False 時回傳 NaN。fold 0 選定程序的 test 分數只落在 0.0604–0.0954，擬合出的截距約 25、斜率約 10.6，概似函數很平，最佳化對極小的輸入差異很敏感。驗證方式：對這 314 個分數隨機加減 1 個 ULP（最小浮點間距）後重擬合 200 次，**有 3 次**回報 "Desired error not necessarily achieved due to precision loss" 而得到 NaN，其餘 197 次的截距都在 24.9765–24.9766。clean run 剛好碰到不收斂的情況。
- 這兩個指標不參與任何選模或門檻決策；`docs/research_v3_metrics_inference_audit_zh.md` 已把它們列為在 fail 少、分數變化小時不穩定的描述性指標；稿件與中文報告沒有引用 nested 的這兩個數值。

## 3. 結論

1. 兩個協定在已 commit、乾淨的程式上重跑，**所有寫進稿件與報告的數字（primary、secondary endpoint、逐窗／逐 fold 的選擇與計數）都完全重現**。
2. 剩下的差異只有兩類：(a) 多執行緒浮點加總造成的 1e-16 級分數差異；(b) 由 (a) 觸發、數值上本來就不穩定的描述性校準指標（temporal 窗 1 差 1e-5；nested fold 0 由數值變 NaN）。
3. 因此 `temporal_formal_clean/`、`formal_clean/` 可以作為「`git_dirty=false` 的存檔版本」，與原正式目錄互相佐證。投稿時引用哪個目錄、以及是否在稿件註明「calibration intercept／slope 在重跑時不穩定」，交由 Fable 5.2 判讀（HANDOFF 第 8 節第二批）。原正式目錄維持不動。
4. 建議（未實作，屬方法層面決定）：若要讓 calibration intercept／slope 可逐位重現，可在 `calibration_intercept_slope` 改用不依賴 BFGS 成功旗標的解法（例如固定迭代的 Newton／IRLS），但這會改變描述性指標的定義，需另開 exploratory 目錄，不可回改正式結果。
