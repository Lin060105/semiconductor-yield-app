# F3 探索性分析計畫（T6 的事前規格）

- 寫定日期：2026-11-17。撰寫者：Claude（Fable 5.2）。
- 用途：給負責實作的模型照著做。**本文件在任何新實驗執行之前寫定；開始執行後不得修改第 2–5 節的規格**。若執行中發現規格有錯，另寫一節「偏離紀錄」說明改了什麼、為什麼，不要直接改原文。
- 相關文件：`HANDOFF.md`（T6）、`docs/review_simulated_zh.md`（M1、M3、m11）。

## 1. 定位與誠實聲明

1. 這四項分析全部是 **exploratory、post hoc**。它們不會取代、修改或重新解釋 primary endpoint；既有的 `results/research_v3/temporal_formal/` 與 `results/research_v3/formal/` 不得被寫入。
2. 設計這份計畫的人（我）已經看過正式結果的全部內容，包括每個時序窗的 test 標籤結果，以及 8 個候選在每個窗的 validation 表現。所以這些分析**不是盲測**。具體來說，我已經知道：
   - 「logistic、不重抽樣、不校準」正好是窗 3 被選中、也是唯一抓到 fail 的設定；
   - 窗 2 的 test 段幾乎沒有可分辨的訊號（ROC-AUC 0.507）。
3. 為了降低事後挑選的空間，下面的固定候選不是依 test 表現挑的，而是依「在看結果之前就已存在於設定檔的預設值」決定（依據寫在 2.1）。
4. 這些分析一律只報效果大小、逐窗計數與描述性區間，**不做顯著性宣稱**，不寫 "significant"、"confirmed"。

## 2. 分析項目

### E1 固定模型時序測試

- 問題：時序結果差，是因為每窗重新選模不穩定，還是固定一個簡單模型也一樣差？
- 做法：沿用 `experiments/temporal_protocol.py`，**不改程式**。把搜尋空間縮成單一候選，程序就等於「固定模型 + 每窗只在 validation 選 threshold」。
- 固定候選（兩個，各跑一次）：
  - `fixed_logistic`：logistic regression、`no_resampling`、80 個特徵、`C=1.0`、`liblinear`、不校準。依據：這是 `config.yaml:53-60` 在 2026-07 就指定的 nested primary baseline。
  - `fixed_rf`：random forest、`no_resampling`、80 個特徵、120 棵樹、深度 10、`min_samples_leaf=2`、不校準。依據：這是 `experiments/modeling.py:84-94` 的預設超參數，也是 `config_temporal.yaml:51-54` 唯一的 RF 設定；策略與 logistic 相同以便對照。
- 其餘設定與 `config_temporal.yaml` 完全相同：四個窗（600/200/200，step 200，含 167 列的最後一窗）、成本 100/2/5、review 上限 20%、unique-score threshold、bootstrap 設定。
- 設定檔草稿：專案根目錄的 `config_temporal_fixed_logistic.yaml`、`config_temporal_fixed_rf.yaml`。
- 輸出目錄：`results/research_v3/exploratory_fixed_logistic/`、`results/research_v3/exploratory_fixed_rf/`。
- 預估時間：各不到 1 分鐘。

### E2 校準方式對照

- 問題：現行 calibrator（對原始分數做 L2 正則化的 logistic，`experiments/nested_protocol.py:88-90`）把分數壓縮到什麼程度？換成未正則化版本，threshold 選擇與機率品質會不會不同？
- 需要的程式改動（唯一一處）：在 `ScoreCalibrator` 增加一個方法名稱 `platt_unpenalized`，實作為 `LogisticRegression(penalty=None, solver="lbfgs")`，輸入同樣是原始分數。**既有的 `sigmoid` 行為一個字都不能變**（正式結果要能重現）。scikit-learn 1.2.2 是否接受 `penalty=None` 要先用一個小測試確認；不接受就改用 `penalty="none"`，並在偏離紀錄註明。
- 執行：E1 的兩個固定候選，各自把 `calibration` 換成 `sigmoid` 與 `platt_unpenalized`，共 4 次。加上 E1 的 2 次不校準，形成 2 個模型 × 3 種校準的對照。
- 輸出目錄：`results/research_v3/exploratory_calibration_<model>_<method>/`（4 個）。
- 一次只變一個因素：這裡只比「有無正則化」，不同時改成 logit 尺度輸入。

### E3 打亂時間順序的對照

- 問題：`review_simulated_zh.md` 的 M1 指出，temporal 與 nested 之間差了成本、上限、比較對象、搜尋空間四件事。要談「時間順序」的影響，必須只改順序、其他全部不動。
- 做法：在 temporal 流程中，把 `(X, y)` 的列順序用固定亂數種子打亂，但窗口大小、成本、上限、8 個候選、threshold 規則全部照 `config_temporal.yaml`。這樣每個「窗」的 train／validation／test 變成隨機抽樣，盛行率與特徵分布不再隨時間變化。
- 需要的程式改動：在 `experiments/temporal_protocol.py` 的 `run()` 增加一個選用設定 `temporal_split.placebo_shuffle_seed`。沒有這個鍵時行為完全不變。有這個鍵時：資料依時間排序後，用 `numpy.random.default_rng(seed).permutation` 打亂 `X`、`y`、`source_row_ids` 三者（同一個排列），`timestamps` 保持排序後的原樣只當作窗口切分用的序號。輸出的 `run_metadata.csv` 要多一欄記錄這個種子。
- 種子：1 到 20，共 20 次（事前固定，不得增減，也不得只報其中一部分）。
- 輸出目錄：`results/research_v3/exploratory_shuffled_order/seed_<NN>/`。
- 預估時間：每次約 2 分鐘，共約 40 分鐘。
- 解讀限制：打亂後的「窗」彼此共用同一個母體，20 次之間高度相關，不能當成 20 個獨立樣本做檢定。只報分布（最小、四分位、中位數、最大）。

### E4 Bootstrap 區塊長度敏感度

- 問題：primary 推論用的區塊長度 25 是事前設定但沒有依據（m11）。
- 做法：寫一支只讀不寫正式目錄的腳本，讀 `results/research_v3/temporal_formal/temporal_test_predictions.csv`，呼叫現有的 `temporal_statistical_inference_rows`，把 `block_length` 依序設為 1、5、10、25、50、100，其他設定不變。
- 輸出：`results/research_v3/exploratory_block_length/block_length_sensitivity.csv`。
- 檢查點：`block_length=25` 那一列必須與正式的 `statistical_inference.csv` 完全相同（效果、CI、p 值到小數第 6 位）；不同就表示腳本有錯，先修腳本。
- 不需要重新訓練模型。

## 3. 要報告的量（每個新目錄都一樣）

逐窗：選到的 threshold、TP／FP／FN、review rate、cost/1,000、no-review cost/1,000、AP、該窗盛行率、top-20% lift、Brier skill、分數的最小值／中位數／最大值。

合併四窗（767 列）：TP／FP／FN、合併的 cost/1,000、與 no-review 的差、該差的 block bootstrap 區間（照既有程式，標示為 descriptive）。

正式結果的對照值（已確認，寫死在報告表格中當參考列）：合併 TP／FP／FN = 2／44／33；合併 cost 4,709.3、no-review 4,563.2、差 +146.0。

## 4. 事前寫定的判讀規則

這些規則只決定「報告裡用哪一句話描述」，不是檢定。

**E1**

- 若兩個固定模型中**至少一個**同時滿足 (a) 合併成本低於正式程序的 4,709.3，且 (b) 四窗中至少三窗的成本不高於正式程序在該窗的成本 → 寫「結果與『選模不穩定是原因之一』一致」。
- 若兩個固定模型的合併成本都不低於 4,709.3 → 寫「固定模型沒有比較好；選模不穩定不足以解釋時序結果」。
- 其他情況 → 寫「結果不一致，無法判斷」。
- 不論哪一種，都要同時報它們對 no-review（4,563.2）的差。**低於正式程序但仍高於 no-review，不能寫成有效益。**

**E2**

- 以「校準後 test 分數的範圍（最大減最小）」與「Brier skill」為主要描述量。
- 若 `platt_unpenalized` 在四窗的分數範圍中位數是 `sigmoid` 的 2 倍以上 → 寫「正則化明顯壓縮了分數」。
- 若兩種校準在每一窗選到的 TP／FP／FN 完全相同 → 寫「壓縮沒有改變決策結果」；否則列出不同的窗。
- 不比較哪一種「比較好」，除非四窗方向一致；即使一致也只寫成描述。

**E3**

- 報 20 次打亂的合併成本差（對各自的 no-review）的分布，以及正式時序結果 +146.0 落在這個分布的哪個位置（例如「高於 20 次中的 k 次」）。
- 若 20 次中至少 15 次的合併成本差小於 0（比 no-review 便宜）→ 寫「在相同成本、上限與候選下，打亂時間順序後程序多半有正效益；這與時間結構是時序結果不佳的原因之一相符」。
- 若 20 次中至少 15 次的合併成本差大於等於 0 → 寫「即使打亂時間順序，這個成本與上限設定下也沒有正效益；時序結果不佳不能主要歸因於時間順序」。
- 介於兩者之間 → 寫「結果不一致」。

**E4**

- 列出六個區塊長度的 CI 與 p 值。若所有長度的 primary CI 都包含 0 → 寫「primary 結論對區塊長度不敏感」。若有任一長度的 CI 不含 0 → 如實列出，並說明 primary 結論仍以事前設定的 25 為準。

## 5. 不可以做的事

- 不可依 E1–E4 的結果回頭更改 primary endpoint、成本係數、窗口設定或正式結果目錄。
- 不可增加計畫外的候選、種子或區塊長度後只報好看的那幾個。若確實需要追加分析，另開一節「計畫外追加」並明確標示。
- 不可把 E1–E4 的任何數字寫進摘要當主要發現；它們只能放在稿件的獨立小節（建議標題 "Post hoc exploratory analyses"）與中文報告的對應章節。
- 不可刪除失敗或結果不好看的執行；失敗的執行要保留錯誤訊息並在報告中列出。

## 6. 需要補的測試

1. `ScoreCalibrator("sigmoid")` 的輸出在改動前後逐位元相同（用固定輸入比對）。
2. `ScoreCalibrator("platt_unpenalized")` 能 fit、輸出落在 0 到 1 之間，且對同一組輸入其係數絕對值不小於 `sigmoid` 版本。
3. 沒有 `placebo_shuffle_seed` 時，`run()` 使用的列順序與現行完全相同。
4. 有 `placebo_shuffle_seed` 時：`X`、`y`、`source_row_ids` 使用同一個排列（任一列的三者仍對應同一筆原始資料）；每個 `source_row_id` 在 test 預測中最多出現一次；同一種子兩次執行結果相同。
5. 沿用既有的「更改未來 test 標籤不會改變選擇」測試模式，確認打亂後仍然成立。
6. E4 腳本在 `block_length=25` 時重現正式的 `statistical_inference.csv`。

## 7. 執行順序與驗證

1. 先完成 T1–T5（工作副本、版本控制、clean rerun）。E1–E4 必須在乾淨的 commit 上執行，讓 provenance 記錄 `git_dirty=false`。
2. 實作 E2、E3 的程式改動與第 6 節的測試；`pytest tests/ -q` 與 `flake8 experiments` 通過後 commit。
3. 依 E4 → E1 → E2 → E3 的順序執行（由不需訓練到最耗時）。
4. 每個新目錄跑 `scripts/validate_research_outputs.py --protocol temporal_primary`。
5. 執行前後各算一次兩個正式目錄的 manifest checksum，確認沒有變動。
6. 結果交回 Fable 5.2 判讀並寫進稿件與報告（`HANDOFF.md` 第 8 節的第二批）。

注意：現行程式把 provenance 的 protocol 寫死為 `temporal_primary`（`experiments/temporal_protocol.py:594-599`）。這些 exploratory 執行的 `run_provenance.json` 也會顯示這個名稱；區分方式是設定檔中的 `project.protocol_version` 與 `project.analysis_class: exploratory`（會被記錄在 `resolved_config.yaml`），以及目錄名稱一律以 `exploratory_` 開頭。報告中引用時必須寫完整目錄名。

## 8. 偏離紀錄

以下在任何 E1–E4 執行**之前**寫下（2026-11-26，Opus 5.5）。第 2–5 節的規格沒有改動。

1. **E4 的檢查點（block_length=25 重現正式結果）只有一個數字不同，原因已知。** A4（`docs/independent_audit_zh.md`）把推論中同時間列的順序固定為 `timestamp, source_row_id`。用修正後的程式重算 `temporal_formal` 的預測：primary 與 Brier 的效果、CI、p 值全部相同（差異 < 1e-16），log loss 的效果、下界、p 值也相同，只有 log loss 的 CI 上界從 0.152167 變為 0.152179（差 1.21e-5），而且新值與 G1 獨立重算的 0.15217886691703392 完全一致。計畫要求「到小數第 6 位完全相同」，這一格無法達成；判定方式改為：primary、Brier 與 log loss 其餘欄位相差 < 5e-7，log loss 上界等於獨立重算值（`tests/test_exploratory_block_length.py`）。E4 仍使用修正後的程式，因為 A4 依計畫要先於 E1–E4 完成。
2. **E4 的輸出目錄用新的 schema 協定驗證。** E4 只產生一張表，沒有 temporal 的必要輸出，無法通過 `--protocol temporal_primary`。在 `schemas/research-output-schema.yaml` 新增 `exploratory_block_length_sensitivity`（只新增，不動既有協定），E4 目錄仍有 `resolved_config.yaml`、`run_provenance.json`、`output_manifest.json` 並用這個協定驗證。設定檔：`config_exploratory_block_length.yaml`；腳本：`scripts/exploratory_block_length.py`。
3. **E3 用一份設定檔加一支執行腳本，而不是 20 份設定檔。** `config_temporal_shuffled_order.yaml` 的 `exploratory.placebo_shuffle_seeds` 事前列出 1–20；`scripts/run_exploratory_shuffled_order.py` 對每個種子設定 `temporal_split.placebo_shuffle_seed` 與 `seed_NN` 輸出目錄後呼叫原本的 temporal runner，所以每個種子目錄的 `resolved_config.yaml` 都記錄了自己的種子。失敗的種子會列出並保留，不會略過。
4. **`run_metadata.csv` 的種子欄只在有設定種子時出現。** 計畫說要多一欄記錄種子；為了讓「沒有這個鍵時行為完全不變」也適用於輸出格式，正式與 E1／E2 的 `run_metadata.csv` 不多出空欄。
5. **E2 的輸出目錄名稱**：`<model>` 用 `logistic`／`rf`，即 `exploratory_calibration_logistic_sigmoid`、`exploratory_calibration_logistic_platt_unpenalized`、`exploratory_calibration_rf_sigmoid`、`exploratory_calibration_rf_platt_unpenalized`。設定檔由 E1 的設定檔只改 `project`、`calibration_methods`、`outputs` 產生（`config_temporal_calibration_*.yaml`）。
6. **scikit-learn 1.2.2 接受 `penalty=None`**（以 `-W error::FutureWarning` 確認沒有棄用警告），所以照原規格實作，沒有改用 `penalty="none"`。

以下在執行**期間**發生（2026-11-26）：

7. **E3 第一批在種子 11 中途崩潰，種子 11–20 分兩次執行。** 第一批在同一個 Python 行程中依序執行；種子 1–10 正常完成（commit `cab58a9`，`git_dirty=false`，validator 通過），種子 11 剛開始就因 matplotlib 預設的 Tk 後端在非主執行緒回收物件而崩潰（`Tcl_AsyncDelete: async handler deleted by the wrong thread`，行程結束碼 3），12–20 沒有執行。處理方式：(a) 失敗的種子 11 目錄改名為 `results/research_v3/exploratory_shuffled_order/seed_11_failed_attempt_1/`，保留當時寫出的 `resolved_config.yaml` 與完整執行紀錄 `e3_batch_log_attempt_1.txt`，沒有刪除；(b) `scripts/run_exploratory_shuffled_order.py` 改用不需視窗系統的 `Agg` 後端，並加上 `--seeds` 只補跑預先列出的種子；(c) 以修正後的 commit 執行種子 11–20。後端只影響畫圖，不影響任何計算；種子 1–10 與 11–20 的 `run_provenance.json` 因此記錄不同的 git SHA，兩者之間只差這支執行腳本與本文件。種子清單、設定與其他規格都沒有改變。
