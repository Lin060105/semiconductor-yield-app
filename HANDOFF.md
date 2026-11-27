# HANDOFF：SECOM 半導體良率專題（給接手製作的模型）

- 撰寫日期：2026-11-13。撰寫者：Claude（只做閱讀與檢查，沒有修改、編譯或執行任何會改變既有資料夾的指令）。
- 讀者：另一個對話裡負責實作的模型。你沒看過前一次對話，請以本文件為準。
- 標示規則：**【確認】** = 我在檔案裡實際看到或用唯讀指令算出來的；**【推測】** = 我的判斷，尚未驗證。
- 路徑縮寫：
  - `ORIG` = `D:\ai操作專題\AutoML_Semiconductor_Yield`（第一代，Gemini 2.5 Pro 製作）
  - `CODEX` = `D:\ai操作專題\AutoML_Semiconductor_Yield_forCodex`（第二代，Codex 製作，內容最新最完整）
  - `CLAUDE` = `D:\ai操作專題\AutoML_Semiconductor_Yield_forClaude`（本資料夾，第三代的專案根目錄；目前只有 `HANDOFF.md`、`CLAUDE.md`、`MEMORY.md`）
- 同一層的 `Pneumonia_*` 三個資料夾是另一個專題，**不要讀、不要動**。

---

## 1. 專題概要

### 1.1 這是什麼

用公開的 UCI SECOM 資料集預測半導體晶圓 pass/fail 的專題。

- 【確認】資料：1,567 筆、590 個匿名 sensor 特徵、104 筆 fail（6.64%）、41,951 個缺值，每筆有時間戳（2008-07-19 到 2008-10-17）。出處：`CODEX/data/README.md`、`CODEX/data/secom_metadata.yaml`、`CODEX/results/research_v2/paper_results_summary.md`。
- 【確認】第一代（`ORIG`）是 PyCaret AutoML + Streamlit 展示 app，README 自稱「v3.0 Ultimate」。出處：`ORIG/README.md`、`ORIG/app.py`。
- 【確認】第二代（`CODEX`）把專題改寫成研究型 benchmark：「Leakage-safe, cost-sensitive fail ranking for highly imbalanced semiconductor yield prediction on the public SECOM dataset」。不主張新演算法、不主張可上線、不主張因果根因。出處：`CODEX/AGENTS.md:27-33`、`CODEX/README.md:9-13`。

### 1.2 要解決的問題

fail 很少但漏掉 fail 的代價高（false negative = escape），誤攔良品也有成本（false positive = overkill）。專題要回答：在不洩漏資料、依時間順序驗證的條件下，模型能不能用合理成本把未來的 fail 排到前面並攔下來。

### 1.3 老師／課程的要求與期限

- 【確認】兩個資料夾裡**沒有**任何課程規定、作業說明、計畫書、評分標準或期限。
- 【確認】唯一的目標線索在 `D:\ai操作專題\簡單解釋.md`（Lin 自己寫的）：專題先後由 Gemini 2.5 Pro 與 Codex 製作、選題與判斷都由 AI 完成；「若沒記錯的話，這個專題的目標是可以達到大學國科會計劃一定會得獎、碩士論文、期刊的程度」；第一代已推到 GitHub：`https://github.com/Lin060105/semiconductor-yield-app`。
- 【確認】Lin 的個人規則（全域 CLAUDE.md）：資工系大三；解釋要符合大三程度；所有 Claude 產出之後會交給 ChatGPT 檢查。
- 【推測】因此本專題最可能的實際用途是「畢業專題／國科會大專學生研究計畫」，期刊是延伸目標。期限未知，見第 7 節 Q1。

### 1.4 我對「該完成到什麼程度」的判斷

Lin 沒有填目標，以下是我的判斷與依據：

- 【確認】`CODEX/docs/publication_readiness_report_zh.md:9-13` 的自評：workshop／short paper 約 82/100、一般應用型 conference 約 70/100、要求外部驗證或演算法貢獻的期刊約 45/100。
- 【確認】主要結果是負面的（見 3.3）。這種結果可以支持一份嚴謹的專題報告或負面結果／可重現性取向的短文，但不能支持「模型有效」的宣稱。
- 【推測】務實的完成線：**一份可重跑、數字可稽核、誠實呈現負面結果的畢業專題成果**（程式 + 正式結果 + 中文專題報告 + 英文稿），並把版本控制與文件矛盾收乾淨。「一定得獎」「期刊」不是只靠製作就能保證的，要先由 Lin 決定是否接受目前定位（第 7 節 Q2）。

---

## 2. 資料夾盤點

閱讀程度：**全** = 完整讀過；**部分** = 讀了一部分（說明讀了什麼）；**未** = 沒有細讀（說明原因）。

### 2.1 `CODEX`（20,090 個檔，其中 18,942 個在 `venv/`）

【確認】git：HEAD `0f5af2c`（2026-05-22，"feat: improve fail threshold prediction workflow"），只追蹤 63 個檔；7 個已追蹤檔有未提交修改，其餘研究內容全部是 untracked。remote：`origin https://github.com/Lin060105/semiconductor-yield-app.git`。

**規則與說明**

| 路徑 | 用途 | 閱讀 |
| --- | --- | --- |
| `AGENTS.md` | Codex 時期的專案規則（禁止批次刪除、研究定位、技術棧）。部分內容已過期，見問題 P7 | 全 |
| `README.md` | 專案入口，描述 v3 流程與指令 | 全 |
| `CHANGELOG.md`、`LICENSE`、`.github/ISSUE_TEMPLATE/bug_report.md` | 第一代留下的社群檔；CHANGELOG 停在 1.0.0 | 全 |

**正式研究程式（`experiments/`，全部 untracked）**

| 路徑 | 用途 | 閱讀 |
| --- | --- | --- |
| `experiments/data_pipeline.py` | 讀 raw SECOM、`LeakageSafePreprocessor`（只在 train fit）、v2 的分層切分 | 全 |
| `experiments/modeling.py` | `make_model`（8 種模型）、`apply_resampling`、`predict_fail_scores` | 全 |
| `experiments/metrics.py` | threshold 候選、AP／PR-AUC、成本、calibration 指標、bootstrap、Wilcoxon | 全 |
| `experiments/operational_metrics.py` | v3 的 escape／review／overkill 成本、review capacity、top-k | 全 |
| `experiments/statistical_inference.py` | endpoint 階層、Holm、corrected resampled t、block bootstrap | 全 |
| `experiments/temporal_drift.py` | PSI、缺值率差、標準化平均差 | 全 |
| `experiments/nested_protocol.py` | v3 secondary：5×3 nested CV；也提供 `build_candidates`、`fit_candidate`、`ScoreCalibrator` 給 temporal 用 | 全 |
| `experiments/temporal_protocol.py` | v3 primary：expanding-window 時序驗證 | 全 |
| `experiments/research_runner.py` | v2：10 seeds × 8 模型 × 4 策略的 repeated holdout | 全 |
| `experiments/reproducibility.py` | `start_run`／`RunRecorder`：鎖 Python 3.9、記錄 git、套件、hash、寫 manifest | 全 |
| `experiments/data_integrity.py`、`experiments/output_validation.py` | raw 檔 SHA-256 驗證；輸出 schema 與 manifest 驗證 | 全 |
| `experiments/__init__.py` | 65 bytes | 未（只確認存在與大小） |

**入口、設定、schema**

| 路徑 | 用途 | 閱讀 |
| --- | --- | --- |
| `run_temporal_experiment.py` + `config_temporal.yaml` | v3 primary 入口與設定 | 全 |
| `run_experiment.py` + `config.yaml` | v3 secondary（nested CV）入口與設定 | 全 |
| `run_research_v2.py` + `config_research_v2.yaml` | v2 入口與設定 | 全 |
| `run_shap_analysis.py` | v2 的 SHAP 診斷；會寫進 `results/research_v2/` | 全 |
| `export_research_model.py` | 匯出 v2 最佳設定的 joblib | 全 |
| `schemas/research-output-schema.yaml` | 三種 protocol 的必要輸出檔與欄位 | 全 |
| `scripts/verify_secom_data.py`、`scripts/validate_research_outputs.py`、`scripts/create_compact_snapshot_manifest.py` | 驗 raw 資料、驗輸出目錄、產 v2 精簡 manifest | 全 |
| `scripts/generate_research_v3_manuscript_assets.py` | 先驗兩個 formal manifest，再產 5 張圖與 `docs/research_v3_verified_results_summary.md` | 全 |
| `scripts/scheduled_push.ps1`、`.autopush.include`、`.autopush.exclude`、`docs/scheduled_push_setup.md` | 定期自動 commit + push 的腳本與說明 | 全 |

**環境與 CI**

| 路徑 | 用途 | 閱讀 |
| --- | --- | --- |
| `.python-version`（3.9）、`requirements-research.txt`、`requirements-dev.txt`、`requirements-legacy.txt`、`requirements.txt` | 依賴分層；`requirements.txt` 只轉指 legacy | 全 |
| `requirements-lock.txt` | pip-compile 產生的 45 套件 hashed lock | 部分（檔頭 + 全部套件名與版本；沒有逐一看 hash） |
| `.github/workflows/ci.yaml` | 裝 lock → 驗資料 → flake8 → pytest → nested smoke → validator | 全 |
| `.flake8`、`.gitattributes`、`.gitignore`、`.dockerignore`、`Dockerfile`、`.devcontainer/devcontainer.json` | 設定檔；Docker／devcontainer 仍是 legacy demo 用 | 全 |
| `venv/` | CPython 3.9.25 虛擬環境（`pyvenv.cfg` 的 home = `D:\anaconda3\envs\semiconductor_env`） | 未（第三方套件；只看了 `pyvenv.cfg` 與 `Scripts/` 清單） |

**測試（`tests/`）**

| 路徑 | 用途 | 閱讀 |
| --- | --- | --- |
| `tests/conftest.py`、`test_core.py`、`test_predict.py`、`test_utils.py` | legacy app 的測試（已追蹤） | 全 |
| `tests/test_reproducibility.py`、`test_research_outputs.py`、`test_statistical_inference.py`、`test_experiments.py` | provenance、v2 snapshot、推論、資料管線 | 全 |
| `tests/test_nested_protocol.py`、`tests/test_temporal_protocol.py` | nested／temporal 的防洩漏與契約測試 | 部分（設定、fixture、全部測試名稱；函式本體沒有逐行讀） |

【確認】測試函式共 53 個（2+2+6+4+6+4+12+6+11），與文件記載的「53 passed」數量一致。`tests/test_experiments.py:27` 等處用相對路徑 `data/...`，**pytest 必須在專案根目錄執行**。

**文件（`docs/`）**

| 路徑 | 用途 | 閱讀 |
| --- | --- | --- |
| `docs/manuscript_draft.md` | 英文研究稿（v3 為主），目前最重要的交付物草稿 | 全 |
| `docs/publication_readiness_report_zh.md` | 投稿成熟度自評 + P0–P2 待辦 + 4 個現成 prompt | 全 |
| `docs/reviewer_response_risk.md` | 12 項審稿風險 | 全 |
| `docs/results_consistency_audit.md`、`docs/research_v3_metrics_inference_audit_zh.md`、`docs/research_v3_verified_results_summary.md` | 稿件數字對 CSV 的稽核；最後一個是腳本產生的 | 全 |
| `docs/temporal_validation_research_v3.md` | v3 協定與輸出契約（中文） | 全 |
| `docs/reproducibility.md` | v2 重現指南（開頭註明 v3 另見他檔） | 全 |
| `docs/clean_machine_verification_2026-07-14.md` | 乾淨環境驗證紀錄（53 passed、flake8 0） | 全 |
| `docs/version_control_inventory_zh.md` | 哪些檔該納入版本控制的清單 | 全 |
| `docs/related_work_matrix.md` | 文獻矩陣 | 全 |
| `docs/project_tutorial.md`、`docs/research_progress_report_zh.md`、`docs/data_pipeline.md` | 入門教學、進度報告、流程圖；三份都停在 v2，已過期 | 全 |
| `docs/figures/research_v3_*.png`（5 張） | 稿件用圖 | 全（5 張都看過） |

**結果（`results/`，全部 untracked）**

| 路徑 | 用途 | 閱讀 |
| --- | --- | --- |
| `results/research_v3/temporal_formal/`（15 檔） | **v3 primary 正式結果** | 部分（`temporal_test_metrics.csv`、`statistical_inference.csv`、`window_summary.csv`、`validation_selection.csv`、`run_metadata.csv`、`run_provenance.json`、`output_manifest.json` 以程式讀出關鍵欄位；其餘大表只驗 checksum） |
| `results/research_v3/formal/`（11 檔） | **v3 secondary 正式結果** | 部分（`statistical_inference.csv`、`outer_fold_selections.csv`、`run_metadata.csv`、`inner_selection_trace.csv` 的筆數與狀態、provenance、manifest；其餘只驗 checksum） |
| `results/research_v2/`（19 檔） | v2 正式 snapshot（早於 provenance 機制） | 部分（`paper_results_summary.md`、`paired_comparisons.csv`、`ablation_results.csv`、`run_metadata.csv`、`compact_snapshot_manifest.json`；大型 CSV 沒逐列讀） |
| `results/research_v3/smoke/`、`temporal_smoke/`、`metrics_inference_*_smoke*/` | smoke 測試輸出，不是研究結果 | 未（可由 raw 資料重建，只看了檔名） |
| `results/research_v2_smoke/`、根目錄 `research_v2_smoke/` | 兩份幾乎相同的 v2 smoke | 未（同上；確認兩份只差 2 個檔） |
| `results/` 根層的 `best_model_summary.csv`、`shap_*.csv/png`、`threshold_sweep.csv` 等 | 更早一次 v2 執行與 exploratory SHAP 的殘留，不是正式結果 | 未（只看了 `run_metadata.csv`） |

**Legacy demo（第一代留下、Codex 小幅修過）**

| 路徑 | 用途 | 閱讀 |
| --- | --- | --- |
| `app.py`、`utils.py` | Streamlit demo 與推論 helper；載入 `output/final_yield_prediction_model.pkl` | 全 |
| `train_upgrade.py`、`generate_report.py`、`step1.py`、`scripts/01_*.py`、`02_*.py`、`03_*.py`、`05_*.py` | PyCaret 前處理／訓練／評估／SHAP 舊腳本（沒有 `04`） | 全 |
| `reports/overfitting_analysis.txt`、`reports/model_comparison.csv`、`reports/model_comparison_benchmark.csv`、`reports/training_report.md` | legacy 報告文字與表 | 全 |
| `reports/*.png`、`output/automl_reports/*.png`、`scripts/SHAP summary.png` | legacy 圖 | 未（legacy 圖，非正式結果） |
| `model_evaluation.ipynb`、`reports/model_evaluation.ipynb`、`.ipynb_checkpoints/` | 早期 notebook（3 格／10 格／空） | 部分（每格的程式開頭與文字輸出） |
| `data/secom_features.txt`、`data/secom_labels.txt` | **raw 資料**（官方 CRLF 版） | 未逐列讀（資料集；確認大小與 metadata 記載一致，並由結果檔確認形狀） |
| `data/secom_processed.csv`、根目錄 `secom_processed.csv`、`reports/secom_processed.csv` | 全資料集先填補再存的 legacy 檔（1,567 列 × 475 欄）；三份內容相同 | 部分（表頭與列數） |
| `required_features.pkl` | 474 個特徵名的 list | 全（已載入檢視） |
| `final_yield_prediction_model.pkl`、`output/…pkl`、`reports/…pkl` | PyCaret 模型 | 未（二進位模型） |
| `logs.log`、`reports/logs.log`、`scripts/logs.log` | PyCaret log（共 22,309 行） | 未（自動產生；只看開頭與行數） |
| `catboost_info/`、`.pytest_cache/`、`__pycache__/` | 自動產生 | 未 |

### 2.2 `ORIG`（321 個檔，其中 229 個在 `.git/`）

【確認】git HEAD `f373a4d`（2026-02-11），工作區乾淨。`CODEX` 的歷史包含它全部的 commit，再多 3 個。

| 路徑 | 用途 | 閱讀 |
| --- | --- | --- |
| `README.md` | 第一代說明，含誇大敘述（見問題 P3） | 全 |
| `app.py` | 第一代 Streamlit app，標示 "Production Ready" | 全 |
| `utils.py`、`tests/*.py`、`requirements.txt`、`.github/workflows/ci.yaml`、`docs/data_pipeline.md`、`.gitignore` | 第一代版本 | 全 |
| `step1.py`、`generate_report.py`、`model_evaluation.ipynb`、`CHANGELOG.md`、`LICENSE`、`data/*` | 與 `CODEX` 同名檔內容相同（用 `diff -rq` 確認） | 以 `CODEX` 版為準 |
| `train_upgrade.py`、`scripts/0*.py`、`Dockerfile`、`.devcontainer/devcontainer.json` | 與 `CODEX` 有差異的舊版 | 部分（只看了 diff 的前段） |
| `reports/model_comparison.csv`、`model_comparison_benchmark.csv`、`overfitting_analysis.txt`、`training_report.md` | 第一代報告 | 全 |
| `reports/model_comparison_final.png` | 用寫死的假數字畫的比較圖（見 P3） | 全（看過圖） |
| 其餘 PNG、`.pkl`、`logs.log`、`catboost_info/`、`.pytest_cache/`、`__pycache__/` | 產物 | 未（legacy 產物／自動產生） |

**結論：`ORIG` 沒有任何 `CODEX` 缺少的有用內容。製作時以 `CODEX` 為唯一來源，`ORIG` 只當歷史對照。**

---

## 3. 目前狀態

### 3.1 架構與各部分如何配合【確認】

```text
raw data (data/secom_*.txt + secom_metadata.yaml)
   │  data_integrity.verify_raw_data_from_config  ← 每個 runner 開跑前都驗 SHA-256
   ▼
data_pipeline.load_raw_secom_dataset  → X(590), y, timestamps
   │
   ├─ v2  research_runner.py   : 10 seeds 分層 60/20/20；train fit 前處理；validation 選 threshold；test 報告
   ├─ v3 secondary nested_protocol.py : 5 outer × 3 inner；inner OOF 選 candidate 與 threshold；outer test 評一次
   └─ v3 primary  temporal_protocol.py: 依時間排序；expanding window（train 600 起，val 200，test 200，step 200，4 窗）
        └─ 共用 nested_protocol.build_candidates / fit_candidate / ScoreCalibrator
   │
   ▼
reproducibility.start_run → resolved_config.yaml、run_provenance.json、output_manifest.json
output_validation.validate_output_directory（對 schemas/research-output-schema.yaml）
   │
   ▼
scripts/generate_research_v3_manuscript_assets.py → docs/figures/*.png、docs/research_v3_verified_results_summary.md
docs/manuscript_draft.md（人工撰寫，數字取自 formal CSV）
```

Legacy demo（`app.py` + `utils.py` + `output/final_yield_prediction_model.pkl`）是另一條獨立的線，和研究結果無關。

重要設計【確認】：

- 前處理順序：去全空欄與零變異欄 → median 填補 → 選 80 個 ANOVA F 特徵（或全部）→ 標準化，全部只在訓練段 fit（`experiments/data_pipeline.py:37-94`）。
- v3 temporal 成本：`100*FN + 2*(TP+FP) + 5*FP`，review rate 上限 20%（`config_temporal.yaml:32-41`、`experiments/operational_metrics.py:16-45`）。
- v3 nested 成本：`100*FN + 5*FP`（`config.yaml:34-39`）。
- threshold 候選 = validation 分數的所有唯一值 + 一個「全不攔」哨兵（`experiments/metrics.py:33-52`）。
- runner 只允許寫到 `results/research_v3/` 底下，且目錄已有輸出時拒絕覆寫（`experiments/temporal_protocol.py:575-593`、`experiments/nested_protocol.py:721-739`）。
- 正式執行強制 CPython 3.9（`experiments/reproducibility.py:19-33`）。

### 3.2 建置與執行【確認來自文件；未在本次重跑】

都在專案根目錄、PowerShell 下執行。文件出處：`CODEX/README.md:59-119`、`CODEX/docs/temporal_validation_research_v3.md:96-156`。

```powershell
# 環境：CPython 3.9.x；文件記載的來源直譯器是 D:\anaconda3\envs\semiconductor_env\python.exe
python -m venv .venv
.venv\Scripts\python.exe -m pip install --require-hashes -r requirements-lock.txt
.venv\Scripts\python.exe scripts/verify_secom_data.py

# 品質檢查
.venv\Scripts\python.exe -m pytest tests/ -q
.venv\Scripts\python.exe -m flake8 experiments --count --statistics

# 研究執行（輸出目錄已存在時要用 --results-dir 指到新目錄）
.venv\Scripts\python.exe run_temporal_experiment.py --smoke-test --results-dir results/research_v3/<new>
.venv\Scripts\python.exe run_temporal_experiment.py --results-dir results/research_v3/<new>   # 約 2 分鐘
.venv\Scripts\python.exe run_experiment.py --results-dir results/research_v3/<new>            # 約 2 小時
.venv\Scripts\python.exe run_research_v2.py --results-dir results/<new>                       # 約 20 分鐘

# 驗證輸出
.venv\Scripts\python.exe scripts/validate_research_outputs.py --results-dir <dir> --protocol temporal_primary
.venv\Scripts\python.exe scripts/validate_research_outputs.py --results-dir <dir> --protocol random_stratified_nested_cv_secondary
```

執行時間來自 `run_provenance.json`：temporal 120.6 秒、nested 7,135 秒；v2 來自 `results/research_v2/run_metadata.csv`：1,206 秒。

注意【確認】：`CODEX` 資料夾原本在 `D:\AutoML_Semiconductor_Yield_forCodex`（`run_provenance.json` 的 `python.executable` 與多份文件都這樣寫），現在搬到 `D:\ai操作專題\` 底下。【推測】既有 `venv\Scripts\pytest.exe`、`pip.exe` 這類啟動器內嵌舊路徑會失效，`venv\Scripts\python.exe -m ...` 應仍可用；最保險是在 `CLAUDE` 裡重建環境。

Legacy demo（不是研究流程）：`pip install -r requirements-legacy.txt` 後 `streamlit run app.py`。

### 3.3 已完成【確認】

- v2：320 個實驗全部成功；最低平均成本組合是 random forest + class_weight（recall 0.790、precision 0.109、PR-AUC 0.177、ROC-AUC 0.725、cost 1156.0）。出處：`CODEX/results/research_v2/paper_results_summary.md`。
- v3 兩套正式結果。我用唯讀程式重算：兩個目錄的 manifest 檔案集合、大小、SHA-256 全部吻合；`resolved_config.yaml` 的 hash 與 provenance 一致。
- v3 temporal（primary）逐窗結果，出處 `CODEX/results/research_v3/temporal_formal/temporal_test_metrics.csv`：

| 窗 | test 筆數 (fail) | 選到的程序 | TP / FP / FN | cost/1,000 | no-review 基準 |
| ---: | ---: | --- | ---: | ---: | ---: |
| 0 | 200 (7) | logistic + class_weight，無校準 | 0 / 5 / 7 | 3,675.0 | 3,500.0 |
| 1 | 200 (6) | random forest + class_weight，sigmoid | 0 / 5 / 6 | 3,175.0 | 3,000.0 |
| 2 | 200 (18) | random forest，無重抽樣，無校準 | 0 / 18 / 18 | 9,630.0 | 9,000.0 |
| 3 | 167 (4) | logistic，無重抽樣，無校準 | 2 / 16 / 2 | 1,892.2 | 2,395.2 |

  合計 35 個 fail 只抓到 2 個。Primary endpoint（cost/1,000 對 no-review 基準）效果 +146.0，95% CI [-118.6, 474.6]，p = 0.341；Brier 差 +0.0234（Holm p = 0.026，較差）；log loss 差 +0.088（CI 含 0）。出處：同目錄 `statistical_inference.csv`。
- v3 nested（secondary）：cost/sample 效果 -0.446，95% CI [-1.252, 0.360]，p = 0.199；四個 secondary 的 Holm p 都是 1.0；五個 outer fold 選到五個不同 candidate（RF 3 次、XGBoost 2 次）。出處：`CODEX/results/research_v3/formal/statistical_inference.csv`、`outer_fold_selections.csv`。
- 稿件 `docs/manuscript_draft.md` 的上述數字與 CSV 一致（我核對了摘要、表 5.1、5.3、5.5）。
- 測試 53 個、CI 設定、hashed lock、raw 資料 hash、5 張圖、文獻矩陣、審稿風險表。

### 3.4 做到一半

- 【確認】版本控制：v2、v3 的程式、設定、結果、文件、6 個測試檔全部沒有 commit。`docs/version_control_inventory_zh.md` 已列好該納管的清單但註明「沒有 stage 或 commit」。
- 【確認】clean-tag 重跑：兩次正式執行都記錄 `git_dirty=true`；`docs/publication_readiness_report_zh.md:144-156` 列為 P0。
- 【確認】引用格式：References 只有連結式清單，未轉 BibTeX（同檔 `:207-214`）。
- 【確認】文件同步：多份文件仍停在 v2（問題 P7）。

### 3.5 還沒開始

- 【確認】fixed-model temporal challenge、外部或第二資料來源、成本情境的依據、temporal robustness 擴充（`docs/publication_readiness_report_zh.md:158-205`）。
- 【確認】正式 SHAP 結果（`results/research_v2/` 內沒有 `shap_*`；稿件明說不報 SHAP）。
- 【確認】中文專題報告、國科會計畫書、簡報：資料夾內都沒有。`docs/project_tutorial.md` 是入門教學不是報告，而且內容停在 v2。

---

## 4. 檢查發現的問題（依嚴重程度）

### P1（最高）研究成果幾乎全部沒有進版本控制，也沒有備份

- 位置：`CODEX` 整個工作區。`git status` 顯示 `experiments/`、`results/`、`schemas/`、`docs/` 大部分、三個 config、四個 `run_*.py`、6 個測試檔都是 `??`。
- 為什麼是問題：第二代的全部價值只存在這台電腦的一個資料夾。誤刪、硬碟故障、或 `scripts/scheduled_push.ps1` 被誤觸，都可能造成損失或把半成品推上公開 repo。
- 建議：製作第一步先在 `CLAUDE` 建立工作副本（任務 T1）；取得 Lin 同意後依 `docs/version_control_inventory_zh.md` 分批 commit（T2）。不要在 `CODEX` 上直接操作 git。

### P2 結果是負面的，與 Lin 寫下的目標有落差

- 位置：3.3 的數字；`CODEX/docs/publication_readiness_report_zh.md:67-88`。
- 為什麼是問題：temporal 驗證下模型比「完全不 review」還貴一點、機率校準比只猜盛行率還差。這不是 bug，是資料與題目的現實（每個 validation 窗只有 6–18 個 fail，threshold 幾乎是在噪音上選的：`validation_selection.csv` 顯示 32 個候選裡有 13 個選到「全不攔」）。但「一定得獎／期刊」無法由這組結果保證。
- 建議：不要為了好看去改 primary endpoint、調成本或挑窗。讓 Lin 決定定位（Q2）。可做的加值是 T6 的 exploratory 分析，並明確標為事後分析。

### P3 第一代含捏造與誇大的內容，而且很可能已公開在 GitHub

- 位置與證據【確認】：
  - `ORIG/step1.py:54-57`（`CODEX/step1.py` 相同）：把 XGBoost／CatBoost 的 Recall、F1、AUC 寫死成 0.865／0.842／0.921／0.892／0.856／0.943，註解寫「這裡使用合理預設值作為圖表呈現」，輸出 `reports/model_comparison_final.png`。我看過 `ORIG/reports/model_comparison_final.png`，圖上正是這六個數字。
  - `ORIG/reports/model_comparison.csv`：實際 PyCaret 結果 XGBoost、CatBoost 的 Recall 都是 0.0、AUC 0.689／0.729。
  - `ORIG/README.md:118-120`：寫 Random Forest AUC 0.78、Recall "High"；同資料夾 `model_comparison_benchmark.csv` 是 AUC 0.7147、Recall 0.0。
  - `ORIG/app.py:19`：`Status: v1.0.0 (Production Ready) | Model: CatBoost/XGBoost Ensemble`。`ORIG/README.md:27-29` 稱 SHAP 可看出 root cause。
  - `ORIG/reports/overfitting_analysis.txt`：以 accuracy 判定 "good generalization"，在 6.6% fail 的資料上沒有意義。
- 【推測】`ORIG` 的 HEAD 就是 GitHub 上的公開內容（`簡單解釋.md` 說 Gemini 版已推上去；我沒有連線確認）。
- `CODEX` 的處理【確認】：`reports/model_comparison_final.png` 已在 05-22 由 `train_upgrade.py:59-68` 用真實比較結果重畫；`reports/model_comparison.csv`、`overfitting_analysis.txt` 已換成真實且保守的內容；`README.md`、`app.py` 已改掉誇大敘述。但 `step1.py` 仍原封不動留在 `CODEX`，執行它會再次蓋掉成假圖。
- 為什麼是問題：捏造數字出現在公開 repo 與 app 上，對專題審查、國科會或投稿都是學術誠信風險。
- 建議：`CLAUDE` 中把 `step1.py` 移到 `legacy/` 並在檔頭加警告，或直接不帶過來（Q3）；公開 repo 要不要更新或下架由 Lin 決定（Q3）；最終報告不得引用任何 `ORIG` 的數字。

### P4 Sigmoid calibration 的實作不是標準 Platt scaling，稿件沒有說明

- 位置：`CODEX/experiments/nested_protocol.py:88-90`（`LogisticRegression(solver="lbfgs", random_state=0)` 直接 fit 在原始分數上，使用 sklearn 預設 L2 正則化 C=1.0）。
- 為什麼是問題：【確認】程式如此。【推測】原始分數範圍很窄時，正則化會把斜率壓小，校準後的分數接近常數，影響 threshold 選擇與 Brier／log loss。`docs/manuscript_draft.md` §4.1、§2.2 只說 "sigmoid calibrator"，讀者會以為是未正則化的 Platt。
- 建議：**不可**回頭修改後重產 formal 結果冒充原結果。做法：在稿件方法節如實描述現行實作；另在 T6 新增 exploratory 比較（未正則化 Platt，例如 `penalty=None` 或在 logit 尺度上），寫入新目錄並補測試。

### P5 CI 在乾淨 checkout 上會失敗

- 位置：`CODEX/tests/test_core.py:8-17`（要求 `data/secom_processed.csv`、`output/final_yield_prediction_model.pkl`、`required_features.pkl`）；`CODEX/tests/test_research_outputs.py:9`（要求 `results/research_v2/`）；`CODEX/.gitignore:20,37-38`（排除 `*.pkl`、`secom_processed.csv`、`required_features.pkl`）；`CODEX/.github/workflows/ci.yaml:38-39`。
- 為什麼是問題：【確認】這幾個 pkl 是早期被追蹤的舊檔，目前還在 git 裡所以暫時存在；`results/research_v2/` 完全未追蹤。【推測】只 commit 程式而不 commit v2 snapshot，CI 的 pytest 步驟就會紅。另外 `docs/clean_machine_verification_2026-07-14.md` 的驗證是把檔案 overlay 上去做的，不等於真正的乾淨 clone。
- 建議：T2 時一併納管 `docs/version_control_inventory_zh.md` 列出的 v2 精簡 snapshot；把依賴 legacy pkl 的 `test_core.py` 檢查改成只在檔案存在時才檢查，或把 legacy 測試獨立出去不進研究 CI。改完用全新 clone 驗證。

### P6 路徑搬遷造成的失效

- 位置：`CODEX/docs/scheduled_push_setup.md:44-45`、`CODEX/docs/clean_machine_verification_2026-07-14.md:36`、`CODEX/docs/publication_readiness_report_zh.md:221`、兩個 `run_provenance.json` 的 `python.executable`。
- 為什麼是問題：文件裡的絕對路徑 `D:\AutoML_Semiconductor_Yield_forCodex` 已不存在；【推測】venv 的 `Scripts\*.exe` 啟動器失效；Windows 工作排程若曾設定過，指向的腳本路徑也已失效。
- 建議：`CLAUDE` 重建 `.venv`；文件一律改用相對路徑；provenance 是歷史紀錄，不要改。

### P7 文件互相矛盾（v2 時期的敘述沒更新）

| 位置 | 過期內容 | 現況 |
| --- | --- | --- |
| `CODEX/AGENTS.md:33`、`:104`、`:111-127` | 正式結果來源是 `results/research_v2/`，摘要只列 v2 數字 | 主稿已改用 v3；`publication_readiness_report_zh.md:36` 明說 v2 不應再進主稿 |
| `CODEX/docs/research_progress_report_zh.md:13-15` | `config.yaml` 是 v2 設定、`run_experiment.py` 是正式入口 | 兩者現在是 v3 nested；v2 是 `config_research_v2.yaml` + `run_research_v2.py` |
| `CODEX/docs/project_tutorial.md:302-303`、`:59` | 用 `run_experiment.py` 展示 v2；CI 跑 `flake8 app.py utils.py tests scripts` | 入口已換；CI 只 lint `experiments` |
| `CODEX/docs/data_pipeline.md:71` | manuscript 以 `results/research_v2/` 為正式來源 | 同上 |
| `CODEX/export_research_model.py:24` | 錯誤訊息叫使用者跑 `python run_experiment.py` | 應為 `run_research_v2.py` |
| `CODEX/README.md:17` vs `:32` | 把 Streamlit demo 列為內容之一，但 demo 模型與研究無關 | 已有說明，尚可；最終要決定 demo 去留（Q7） |
| `CODEX/CHANGELOG.md` | 停在 1.0.0（2026-02-11），還寫 CatBoost 提升 recall | 沒有 v2／v3 紀錄 |

建議：T3 統一修正；`AGENTS.md` 的有效規則已整理進本資料夾的 `CLAUDE.md`。

### P8 稿件的用語與呈現問題（不影響數字）

- `docs/manuscript_draft.md` §5.3 稱 log loss 的區間為 "percentile CI"；程式實作是 basic（reverse percentile）bootstrap：`experiments/statistical_inference.py:187-192`。
- §4.6 寫 "configured dependence correction of 0.45"；0.45 是由 `1/n + mean(n_test/n_train)` 算出來的（`statistical_inference.py:108-109`），不是設定值。
- §2.3、§4.6 稱 moving-block bootstrap 並引用 Künsch；程式用 `% n_pairs` 繞回（`statistical_inference.py:177`），是 circular block bootstrap。應如實描述，引用是否要補由 T3 查證後決定，**不可憑記憶捏造引用**。
- 摘要同時寫「平均成本 4,593.1」（四窗平均）與「效果 +146.0」（767 列 pooled）。兩者算法不同：四窗平均的差是 +119.3（由 `utility_per_1000_wafers` 平均 -119.25 可得），pooled 的差是 +146.0。應加一句說明。
- §5.1 表格沒有 TP／FP／FN 欄；`reviewer_response_risk.md:67` 自己也建議保留逐窗計數。
- `docs/figures/research_v3_temporal_calibration.png`：最高分那一箱平均預測約 0.51、實際 fail 率約 0.08。【推測】主要來自窗 0 選到未校準的 class_weight logistic（threshold 0.958），圖是把四個不同模型的分數混在一起分箱；稿件 §7 已提到 pooled 的限制，可再講清楚。

### P9 其他較小的問題

- `CODEX/run_shap_analysis.py:99-106`：直接寫進 `results/research_v2/`，會讓該目錄與 `compact_snapshot_manifest.json` 所描述的精簡 snapshot 混在一起，也違反「不動正式目錄」的原則。要跑 SHAP 時應先加 `--results-dir` 參數寫到新目錄。
- `CODEX/scripts/scheduled_push.ps1:43,80-81`：`git add -u` 後自動 commit、push。製作期間不要執行；是否保留見 Q4。
- `CODEX/Dockerfile:16-18`、`.devcontainer/devcontainer.json`：安裝的是 legacy demo 依賴，與研究環境無關。
- 重複檔：`secom_processed.csv` 三份相同；`research_v2_smoke/` 與 `results/research_v2_smoke/` 幾乎相同；`results/` 根層有更早一次 v2 的殘留與 exploratory SHAP。
- `CODEX/__pycache__/` 同時有 cpython-313 與 cpython-39 的 pyc，表示有人用 3.13 跑過根目錄腳本；正式流程必須用 3.9。
- `CODEX/tests/test_reproducibility.py` 的 round-trip 測試依賴 `git` 可用且專案是 git repo；`CLAUDE` 的工作副本要保留 `.git`。
- `experiments/metrics.py:149-156` 的 `recall_at_top_k` 用 `np.argsort(scores)[::-1]`（同分時順序不穩定），而 `operational_metrics.py:116` 用穩定排序。【推測】同分很多時兩處 top-k 可能有微小差異；列為低優先的查核項。
- v2 的 `results/research_v2/` 沒有 `run_provenance.json`（早於該機制），`compact_snapshot_manifest.json` 只證明目前檔案的 checksum。這是已揭露的限制，不要補寫假的 provenance。

---

## 5. 完成標準與限制

### 5.1 完成標準（預設版本；Q1、Q2 的回答可能調整）

1. `CLAUDE` 內有一份可獨立運作的專案：全新 `.venv`（CPython 3.9 + hashed lock）下，`verify_secom_data.py` 通過、`pytest tests/ -q` 全過、`flake8 experiments` 為 0。
2. 既有兩個 formal 目錄原封不動帶過來，`validate_research_outputs.py` 對兩者都通過。
3. 所有文件對「正式結果來源、入口指令、設定檔」的說法一致，沒有 P7 表中的矛盾。
4. 稿件與報告中的每個數字都能指到一個 CSV 的欄位；沒有任何來自 `ORIG` 或 legacy `reports/` 的數字。
5. P3 的捏造內容不存在於 `CLAUDE` 的可執行路徑與對外文件中。
6. 交付物齊全：英文稿（修正 P4、P8）、一份繁體中文專題報告（大三程度可講解）、可重現指南。
7. （需 Lin 同意）乾淨 commit + clean rerun，新目錄的 provenance 為 `git_dirty=false`，且與現有 formal CSV 的差異已列表說明。

### 5.2 不能違反的規定

- 【確認，來自 `CODEX/AGENTS.md:5-25` 與 Lin 的全域規則】禁止批次刪除：不用 `rm -rf`、`rm -r`、`Remove-Item -Recurse`、`del /s`、`rd /s`、`rmdir /s`。一次只刪一個路徑明確的檔案；需要批次刪除就停下來請 Lin 手動處理。
- 不修改、不搬移、不刪除 `ORIG` 與 `CODEX` 內任何檔案；它們是唯讀來源。
- 不修改任何有 `output_manifest.json` 的正式結果目錄；新分析一律寫新目錄、先寫 config 再執行。
- 不捏造實驗結果、引用、DOI、期刊名稱（`CODEX/AGENTS.md:151`）。
- 不宣稱 production-ready、fab-ready、state-of-the-art、外部驗證、因果根因；SHAP 與 PSI 只能說是關聯。
- 不在看過結果後更改 primary endpoint、成本係數、窗口設定來讓數字變好；事後分析必須標為 exploratory。
- 正式研究只用 CPython 3.9 與 `requirements-lock.txt`；不要升級 scikit-learn、imbalanced-learn、PyCaret 等版本。
- commit 已獲 Lin 同意（見 7.0）；push 只在 T7 總驗證後進行一次。不 force push、不改寫歷史、不執行 `scripts/scheduled_push.ps1`。
- 不讀取或輸出任何 `.env`、金鑰、token。
- 對話用繁體中文；程式碼、註解、commit message、README 用英文；做法要符合大三程度，優先簡單可維護。

---

## 6. 製作計畫

依序執行。每個任務完成後更新 `CLAUDE/MEMORY.md`。

### T1 建立工作副本與基準

- 目的：在不動 `CODEX` 的前提下取得可工作的專案，並留下「修改前」的基準數字。
- 會動到：只在 `CLAUDE` 內新增檔案。
- 步驟：
  1. 把 `CODEX` 的內容複製到 `CLAUDE`，**排除** `venv/`、`__pycache__/`、`.pytest_cache/`、`catboost_info/`、`.ipynb_checkpoints/`、三個 `logs.log`。保留 `.git/`（測試與 provenance 需要）。不要覆蓋已存在的 `HANDOFF.md`、`CLAUDE.md`、`MEMORY.md`。`AGENTS.md` 會一起帶過來，T3 再處理。
  2. 複製後比對兩個 formal 目錄與 raw 資料的 SHA-256 與來源一致。
  3. 用 `D:\anaconda3\envs\semiconductor_env\python.exe -m venv .venv` 建立環境（若該直譯器不存在，停下來問 Lin），再依 3.2 安裝 lock。
  4. 依序跑：`verify_secom_data.py`、`pytest tests/ -q`、`flake8 experiments --count --statistics`、兩個 validator、`run_temporal_experiment.py --smoke-test --results-dir results/research_v3/claude_smoke_01`。
- 先後關係：所有任務的前置。
- 驗證：預期 53 passed、flake8 0、兩個 validator 輸出 JSON 且 `file_count` 為 14 與 10。任何不符先記錄原因，不要急著改程式。`git status` 的 untracked 清單應與 `CODEX` 相同（多了三個交接檔與新環境、smoke 目錄）。

### T2 版本控制整理（需 Lin 同意才執行 commit）

- 目的：解決 P1、P5。
- 會動到：`.gitignore`、`tests/test_core.py`、`.github/workflows/ci.yaml`（視需要）。
- 步驟：
  1. 依 `docs/version_control_inventory_zh.md` 列出要納管與不納管的檔案，對照實際 `git status`，把清單給 Lin 看。
  2. 把 `.venv/`、新的 smoke 目錄加入 `.gitignore`。
  3. 修 `tests/test_core.py`：legacy 產物改為「存在才檢查」或移到獨立的 legacy 測試檔。
  4. Lin 同意後分批 commit（環境與資料 metadata → experiments 與 configs → tests 與 CI → v2 精簡 snapshot → docs → v3 formal 結果）。不 push，除非 Lin 另外同意。
- 先後關係：T1 之後；T5 之前必須完成。
- 驗證：`git status` 乾淨；另外 `git clone` 到暫存目錄，在全新環境跑 CI 的每一步都通過。

### T3 文件一致化與稿件修正

- 目的：解決 P4（揭露）、P7、P8。
- 會動到：`AGENTS.md`（或以 `CLAUDE.md` 取代後改為轉指）、`README.md`、`docs/manuscript_draft.md`、`docs/research_progress_report_zh.md`、`docs/project_tutorial.md`、`docs/data_pipeline.md`、`docs/reproducibility.md`、`docs/scheduled_push_setup.md`、`export_research_model.py`、`CHANGELOG.md`。
- 步驟：
  1. 逐項修正 P7 表格；絕對路徑改為相對路徑。
  2. 稿件：方法節如實描述 calibrator 實作與 bootstrap 類型；修正 P8 的用語；§5.1 表補 TP／FP／FN；摘要補一句說明 window mean 與 pooled effect 的差別。
  3. 修改稿件後重跑 `scripts/generate_research_v3_manuscript_assets.py`（它只寫 `docs/`）。
  4. CHANGELOG 補上 v2、v3 的實際變更（只寫發生過的事）。
- 先後關係：T1 之後；可與 T2 並行，但 commit 要等 T2 的同意。
- 驗證：`pytest tests/ -q`（`test_research_outputs.py` 會檢查稿件中兩句固定文字：`Formal SHAP results are not currently present` 與 `does not report SHAP rankings`，不要刪）；用搜尋確認文件中不再出現把 `run_experiment.py`／`config.yaml` 當成 v2 的句子；隨機抽 10 個稿件數字對回 CSV。

### T4 清除誤導與 legacy 整理

- 目的：解決 P3、P9 的重複檔。
- 會動到：`step1.py`、`generate_report.py`、`train_upgrade.py`、`scripts/0*.py`、`reports/`、根目錄重複檔、`Dockerfile`、`.devcontainer/`（依 Q3、Q7 的決定）。
- 步驟：
  1. 預設做法：新增 `legacy/` 目錄，把 PyCaret 舊腳本移入，`step1.py` 檔頭加上「含寫死數值，不得用於任何報告」的警告；`README.md` 說明 legacy 與研究的界線。
  2. 重複檔與殘留輸出列成清單給 Lin，逐一確認後一次刪一個。
  3. Demo 的去留依 Q7。
- 先後關係：T2 之後（移動檔案要有 git 保護）。
- 驗證：`pytest` 全過；搜尋 `0.865`、`0.943`、`Production Ready`、`root cause`（因果語意）在對外文件與可執行路徑中不再出現。

### T5 Clean-tag 重跑（需 Lin 同意）

- 目的：消除 `git_dirty=true`（3.4）。
- 會動到：新增兩份 config（只改 `outputs.results_dir`）、新增 `results/research_v3/temporal_formal_clean/` 與 `formal_clean/`。
- 步驟：照 `docs/publication_readiness_report_zh.md:218-236` 的 Prompt A。nested 約需 2 小時，放背景執行。
- 先後關係：T2、T3、T4 都 commit 之後。
- 驗證：兩個新目錄 validator 通過且 `git_dirty=false`；逐檔比對新舊 CSV，列出差異表。【推測】同一環境、同一 seed 下數字應完全相同；若不同，先查原因再決定哪一份當投稿來源，不可自動覆蓋。

### T6 Exploratory 補強分析（可選，依 Q2）

- 目的：回答「temporal 失敗是選模不穩還是資料本身沒有可外推訊號」，並量化 P4 的影響。
- 會動到：新增 config、`experiments/` 內新增小函式或參數、新增測試、新結果目錄 `results/research_v3/temporal_fixed_exploratory/` 等。
- 步驟：
  1. Fixed-model challenge：照 `publication_readiness_report_zh.md:238-256` 的 Prompt B（固定 logistic 與固定 random forest，同四窗、同成本、同 20% 上限）。
  2. Calibration 對照：`ScoreCalibrator` 加一個未正則化選項，預設行為不變；在新目錄跑一次比較。
  3. 補測試：不讀未來標籤、列唯一性、threshold 來源、manifest 驗證。
- 先後關係：T5 之後（或 Lin 決定跳過 T5 時在 T4 之後）。
- 驗證：新目錄 validator 通過；既有 formal 目錄 checksum 不變；稿件中這些結果放在獨立小節並標明 exploratory、post hoc。

### T7 最終交付物與總驗證

- 目的：產出 Lin 實際要交的東西。
- 會動到：`docs/` 新增中文報告（預設檔名 `docs/project_report_zh.md`）；視 Q5 產出 Word／簡報。
- 步驟：
  1. 中文專題報告：動機、資料、防洩漏設計、三套協定、結果（含負面結果的解讀）、限制、未來工作；用大三能講解的語言，術語附說明。
  2. 更新 `docs/project_tutorial.md` 成 v3 版的口頭報告指南。
  3. 英文稿定稿；引用轉 BibTeX 並逐筆核對（需連網查證，查不到就標 TODO）。
  4. 全套重跑 T1 的驗證指令。
- 先後關係：最後。
- 驗證：5.1 的 7 條逐條打勾；最終回報列出每條的證據（指令輸出或檔案路徑）。

---

## 7. 待確認事項

### 7.0 Lin 已回答的部分（2026-11-13，優先於本文件其他段落的舊敘述）

- **Q1 已答**：沒有要交給誰，也沒有期限。如果做得夠好，Lin 會把內容內化後自己拿去投期刊或寫論文。→ 交付對象是 Lin 本人：成果必須讓他讀得懂、講得出來、每個數字查得到來源。T7 的中文報告因此是必要項目，不是附帶品。
- **Q2 已答**：Lin 交給 Claude 決定。**決定：採用「誠實的負面結果 benchmark」定位**，不換題、不改 primary endpoint。理由：這是現有證據唯一撐得住的說法；改 endpoint 或挑結果會讓整份研究失去可信度。T5、T6 都要做，用來把分析做深（T6 的結果一律標 exploratory）。
- **Q3 已答**：「留存 git 即可」。【Lin 已確認此解讀】第一代的捏造內容不需要從 GitHub 下架或改寫歷史，保留在 git 歷史裡就好；`CLAUDE` 的工作目錄中則不再保留 `step1.py` 這類含寫死數值的腳本（從工作樹移除，歷史仍查得到），對外文件不引用它們。T4 第 1 步因此改為：`step1.py` 不移入 `legacy/`，直接從工作樹移除（一次刪一個檔）。
- **Q4 已答**：允許 commit 與 push。→ T2、T5 不必再逐次徵求同意；每批 commit 前仍先列出清單。因為 remote 是公開 repo，**push 放在 T7 總驗證通過之後一次進行**，push 前把將要公開的變更摘要給 Lin 看一眼。仍然禁止 force push、改寫歷史，且不執行 `scripts/scheduled_push.ps1`。
- Lin 同時說明：回答這些問題不代表開始製作，目前仍只做規劃。
- **2026-11-26：其餘決定全部交給 Claude**（Lin：「全部都你來決定，我根本不了解這個專題」）。Claude（Opus 5.5）的決定：
  - Q5：維持繁體中文 Markdown 報告＋英文 Markdown 稿。沒有交付對象與期限（Q1），轉 Word／簡報等真的需要時再做。
  - Q6：這一輪不加第二個資料集，列為 future work。它是期刊等級最大的缺口（`docs/project_report_zh.md` 第 8、9 節），但等於一個新研究；Lin 讀懂現有結果之前擴大範圍，只會更難掌握。
    - **2026-11-28 改為先查可行性**：Lin 表示要等全部完成後才讀（「我沒有要讀懂，等全部好了我再來讀」），上面的理由不再成立。G4 調查結果與事前寫定的做／不做規則在 `docs/second_dataset_feasibility_zh.md`；最有希望的候選（Infineon／KAI，Zenodo）要下載後才能判斷，下載需 Lin 同意。Lin 同意後（「可以下載」）檢查：時間戳只是每片晶圓製程內的第幾筆，排不出晶圓之間的先後，不符合第 2 條規則，**決定不做**，專題以 SECOM 單一資料集定稿；稿件 Limitations 與報告第 8、9 節已補上。兩個備案依事先的規則不再追。
  - Q7：Streamlit demo 維持 T4 的處理（留在根目錄，標明與研究無關）。
  - Q8：沿用同一個 repo，研究版在 `research-v3` 分支（已 push）。
  - Q9：已確認可用。`.venv` 以 `D:\anaconda3\envs\semiconductor_env`（CPython 3.9.25）建立，T7 兩輪驗證都通過。
  - 外部審查：仍然要做（Lin 的全域規則是 Claude 的產出都交給 ChatGPT 檢查）。Lin 只負責把 `docs/batch2_method_decisions_zh.md`、`docs/manuscript_draft.md`、`docs/exploratory_results_summary.md` 交給 ChatGPT，再把回覆貼回來；逐條核對、修改、重跑稽核由 Claude 做，說錯的意見不照改。
    - **2026-11-27 取消**：Lin 表示不做 ChatGPT 審查（「我沒有要chatgpt審查」）。改由 Claude 自我複核 7 個問題（同一個模型，不等於獨立審查），結果在 `docs/batch2_method_decisions_zh.md` 最後一節：修正 E1「重選增加誤報」寫得太廣的措辭、補上 E2「校準斜率為正」的條件與實測（RF 雙胞胎「差異來自種子」那句也加上同樣條件），E3 的描述量改用 lift 這個名稱；其餘 3 題維持。合併 `main` 因此不再等外部審查。
    - **2026-11-27 已合併**：Lin 看過摘要後同意（「公開成 main」），`main` 以 fast-forward 前進到 `research-v3`，沒有改寫歷史，第一代內容留在 git 歷史中。之後仍在 `research-v3` 上工作，要公開時再 fast-forward `main`。
    - 合併後 GitHub CI 失敗，原因是 `ubuntu-latest` 換成 26.04、沒有 Python 3.9；`ci.yaml` 已固定為 `ubuntu-24.04`（細節見 `MEMORY.md`「已知問題的成因」）。
    - 線上 demo 啟動後在 SHAP 分頁出現 `TypeError`（合併前就有的錯：`st.image` 用了 streamlit 1.31.1 沒有的參數），已修正；README 的 demo 徽章改連到實際部署的網址。
  - 合併進 `main`：外部審查的修改完成後再合併，避免公開兩次。`main` 是 `research-v3` 的祖先，可以 fast-forward。demo 相關檔案在兩個分支間只有顯示文字與註解的差異，外加 `app.py` 多一個說明框、刪掉一行沒用到的 `import os`；`requirements.txt` 改為引用 `requirements-legacy.txt`，套件版本與 `main` 相同，只少了 pytest、flake8，多了 PyYAML、imbalanced-learn。Streamlit Cloud 的部署設定沒有查證，合併後要確認 demo 仍能啟動。
  - 8.3 節列給 Lin 的手動批次刪除：不做。那些檔都被 `.gitignore` 排除、不影響研究，刪除又需要批次操作。
  - Q1 的交付對象是 Lin 本人，而 Lin 表示還不了解專題，所以之後的工作以「讓 Lin 讀得懂、講得出來」為優先。

Q5–Q9 已在 2026-11-26 交給 Claude 決定（見上一項）；下表保留原始問題與預設做法。

### 7.1 問題總表

| # | 問題 | 建議的預設做法 | 影響 |
| --- | --- | --- | --- |
| Q1 | 這個專題實際要交給誰、什麼時候交？（畢業專題／國科會大專生計畫／課程／投稿） | 當成畢業專題成果，沒有硬期限，照 T1→T7 做 | 決定 T7 的交付物與 T5、T6 做不做 |
| Q2 | 是否接受「誠實的負面結果 benchmark」這個定位？ | 接受；不為了好看改 endpoint。加做 T6 增加分析深度 | 若不接受，需要換題或找新資料，現有計畫要重寫 |
| Q3 | GitHub 上第一代的捏造圖與誇大敘述要怎麼處理？`step1.py` 要留嗎？ | 本機移入 `legacy/` 加警告；等 `CLAUDE` 版穩定後，經你同意用新版覆蓋公開 repo 的 README 與圖 | T4；是否 push |
| Q4 | 是否允許我（製作的模型）commit？push？`scheduled_push.ps1` 要保留嗎？ | 允許本機 commit，每批先給你看清單；不 push；自動推送腳本停用 | T2、T5 能否進行 |
| Q5 | 最終報告的語言與格式？ | 繁體中文 Markdown 報告 + 英文稿維持 Markdown；需要 Word／簡報再另外轉 | T7 |
| Q6 | 要不要找第二個資料集做外部驗證？ | 這一輪不做，列為 future work（不得用合成資料假裝外部驗證） | 若要做，是一個新的大任務，期刊目標才有機會 |
| Q7 | Streamlit demo（legacy PyCaret 模型）要保留、改接研究模型，還是移除？ | 保留在 `legacy/` 並明確標示與研究無關 | T4；`Dockerfile`、devcontainer 的去留 |
| Q8 | `_forClaude` 是否沿用同一個 GitHub repo（`semiconductor-yield-app`）？ | 保留同一 remote 但不 push；等你決定 | T2 |
| Q9 | Python 3.9 來源 `D:\anaconda3\envs\semiconductor_env` 還在嗎？ | 假設在（本次看到 `D:\anaconda3\envs\semiconductor_env` 目錄存在，未驗證能否執行） | T1 第 3 步 |

---

## 8. 模型分工（2026-11-16，Lin 要求；先做 Fable 5.2 的部分）

原則：需要統計與方法判斷、寫錯會傷到研究可信度的工作給 Fable 5.2；步驟明確、靠執行與驗證就能確認對錯的工作給 Opus 5.5。

**Fable 5.2 第一批（不需要執行環境，只在 `CLAUDE` 新增文件，可在 T1 之前做）**

| 代號 | 工作 | 產出 | 對應 |
| --- | --- | --- | --- |
| F1 | 以嚴格審稿人角度審 `docs/manuscript_draft.md`，逐句對 formal CSV | `docs/review_simulated_zh.md` | P8、Prompt D |
| F2 | 稿件修訂稿：如實描述 calibrator 與 bootstrap、補 TP/FP/FN 表、說明 window mean 與 pooled 的差別 | `docs/manuscript_draft.md`（修訂版，T1 複製時不覆蓋） | T3 的稿件部分、P4、P8 |
| F3 | T6 的預先指定分析計畫：固定模型、calibration 對照的假設、指標、判讀規則，在看到任何新結果前寫定 | `docs/exploratory_analysis_plan.md` + 兩份 config 草稿 | T6 的設計 |
| F4 | 中文專題報告初稿（只用已驗證的 v3 數字，大三可講解） | `docs/project_report_zh.md` | T7 第 1 步 |

**Opus 5.5（依 F3、F2 的文件執行）**：T1 建副本與環境、T2 版本控制與 CI、T3 其餘文件的路徑與入口修正、T4 legacy 清理、T5 clean rerun 的執行、T6 依 F3 實作程式與測試並執行、T7 的格式轉換與 BibTeX 整理。

**Fable 5.2 第二批（Opus 做完後）**：判讀 T5 新舊結果的差異、解讀 T6 結果並寫進稿件與報告、最終稿件與報告的數字稽核。

> **2026-11-26 分工變更**：Lin 決定第二批改由 Opus 5.5 執行，不額外付費使用 Fable 5.2（原話：「用opus繼續，我沒買MAX的方案」）。執行紀錄見 8.3；所有方法判斷列在 `docs/batch2_method_decisions_zh.md`，供 Lin 交給外部審查。

### 8.1 第一批已完成（2026-11-17）

`CLAUDE` 目前除了三個交接檔，還有以下檔案。**T1 複製 `CODEX` 時不可覆蓋它們**（尤其 `docs/manuscript_draft.md` 是修訂版，比 `CODEX` 的新）：

| 檔案 | 內容 | 給 Opus 的注意事項 |
| --- | --- | --- |
| `docs/review_simulated_zh.md` | F1 模擬審稿：5 項主要修訂、11 項次要修訂 | 標「待 T6」「待 T7」的項目是你的待辦 |
| `docs/manuscript_draft.md` | F2 修訂稿：由 `CODEX` 版複製後改了 21 處文字與表格，數字全部取自 formal CSV | 保留測試要求的兩句 SHAP 文字；T3 的「稿件」部分已完成，T3 只剩其他文件 |
| `docs/figures/research_v3_*.png` | 5 張圖，自 `CODEX` 原樣複製 | 與 `CODEX` 相同，覆蓋與否無差別 |
| `docs/exploratory_analysis_plan.md` | F3：E1–E4 的事前規格、判讀規則、需補的測試 | T6 以此為準，取代本文件 T6 的步驟敘述；開始執行後不得改規格，偏離寫在該檔第 8 節 |
| `config_temporal_fixed_logistic.yaml`、`config_temporal_fixed_rf.yaml` | E1 的設定草稿，由 `config_temporal.yaml` 只改 project、search_space、outputs 產生 | 尚未用正式環境載入驗證；T6 前先跑一次 `--smoke-test` 到別的目錄確認可用 |
| `docs/project_report_zh.md` | F4 中文專題報告初稿 | T5、T6 完成後第 7、8 節要更新 |
| `scripts/independent_recompute_v3.py` | G1：不 import `experiments/` 的獨立重算腳本，只讀不寫 | T1 後在 3.9 環境對副本重跑一次（`python -B scripts/independent_recompute_v3.py .`） |
| `docs/independent_audit_zh.md` | G1 重算結果、G2 防洩漏發現、給 Opus 的 A1–A5 測試規格 | **A1–A5 是 T6 的一部分，先於 E1–E4 做**；新測試若失敗代表真的有洩漏，停下來回報，不要放寬斷言 |

第二批（G1、G2，2026-11-17）新增的檢查發現，細節在 `docs/independent_audit_zh.md`：

- 【確認】v3 兩個正式結果的逐窗／逐 fold 指標、效果、p 值、Holm 值、信賴區間都能由預測檔與原始標籤獨立重現；唯一差異是時序 log loss 信賴區間上界差 1.2e-5，與同時間戳列的排序不穩定有關（14 組、29 列），不影響結論。
- 【確認】`tests/test_temporal_protocol.py` 的 `test_future_test_labels_cannot_change_locked_temporal_selection` 沒有真的測到未來標籤（建立了 `changed_future_y` 卻沒使用）。實際風險低，但測試要重寫（A1）。
- 【確認】nested 的洩漏測試只翻轉 test 標籤，沒改 test 特徵（A2 補）。
- 【確認】research v2 的「最佳模型」是依 test 成本挑的（`experiments/research_runner.py:339-343`），recall 0.790、cost 1156.0 偏樂觀；引用處要加註（併入 T3）。
- 【未做】G3 文獻查證、G4 第二資料集可行性都需要上網，尚未進行。（G3 已在 T7 完成，見 8.2；G4 的網路調查在 2026-11-28 完成，見 7.0 的 Q6。）

第一批新增的檢查發現（已寫入上述文件，本文件第 4 節沒有的）：

- 【確認】temporal 與 nested 兩個協定除了切分方式，還差了成本公式、review 上限、比較對象、候選數量，不能直接對比（審稿 M1）。nested 的 selected procedure 平均標記 54.4% 的晶圓、baseline 70.0%。
- 【確認】時序的 Brier 劣勢幾乎全部來自窗 0（Brier skill -2.195，其餘三窗 -0.06 到 +0.01），該窗選到未校準的 class-weight logistic（審稿 M2）。
- 【確認】P4 有了資料佐證：窗 1 校準後的 200 筆 test 分數全部落在 0.068–0.126。
- 【確認】時序 top-20% lift 逐窗為 2.14、0.83、0.56、2.46；窗 2 的 ROC-AUC 為 0.507。
- 【更正】第 4 節 P2 原寫「32 個候選裡有 15 個選到全不攔」，正確是 13 個（`validation_tp` 與 `validation_fp` 都是 0 的列數）；已改。

### 8.2 Opus 5.5 執行紀錄（2026-11-26）

T1–T6 完成；T7 中屬於 Opus 的 BibTeX 與引用核對完成。全部 commit 在 `research-v3` 分支，`main` 沒有動，**尚未 push**。

| 任務 | 狀態 | 證據 |
| --- | --- | --- |
| T1 工作副本與基準 | 完成，兩輪驗證 | `MEMORY.md` 的 T1 一節；53 passed、flake8 0、兩個 validator 通過（14／10 檔） |
| T2 版本控制 | 完成 | 分批 commit；乾淨 clone + 全新 `.venv` 跑完 CI 每一步都通過（兩次）；發現並修正結果檔 CRLF 會被 git 改寫、導致 manifest 對不上的問題（`.gitattributes` 對 `results/research_v2/**`、`results/research_v3/**` 設 `-text`） |
| T3 文件一致化 | 完成 | P7 表全部處理；稿件摘要 16 個數字對回 CSV 全部吻合；`generate_research_v3_manuscript_assets.py` 重跑後 5 張圖與摘要逐位元相同 |
| T4 legacy 整理 | 完成（demo 刻意留在根目錄，原因見 `MEMORY.md`） | `step1.py` 已刪；PyCaret 腳本在 `legacy/`；可執行路徑與對外文件已無 0.865／0.943／"Production Ready" |
| T5 clean rerun | 完成 | `docs/clean_rerun_comparison_zh.md`；`temporal_formal_clean/`、`formal_clean/` 皆 `git_dirty=false`，稿件用到的數字全部重現 |
| T6 A1–A5 | 完成，**沒有找到洩漏** | `docs/independent_audit_zh.md` 最後兩節；新測試經 mutation 檢查確認抓得到洩漏；pytest 65 passed |
| T6 E1–E4 | 全部執行完成 | `docs/exploratory_results_summary.md`（腳本產生）；與計畫不同之處記在 `docs/exploratory_analysis_plan.md` 第 8 節（共 7 項，含 E3 第一批在種子 11 崩潰後補跑） |
| T7 BibTeX 與引用核對 | 完成，留 2 項 TODO | `docs/references.bib`（17 筆，每筆附查證來源）；稿件參考文獻修正 5 處 |

**交給 Fable 5.2 第二批的事項**

1. 判讀 T5：稿件數字全部重現；唯一不穩定的是描述性的 calibration intercept／slope（nested fold 0 重跑時 BFGS 不收斂變成 NaN；temporal 窗 1 差 1e-5）。請決定投稿引用原目錄或 `*_clean` 目錄，以及稿件是否要註明。
2. 判讀 E1–E4 並寫入稿件（獨立小節，建議標題 "Post hoc exploratory analyses"）與 `docs/project_report_zh.md` 第 7、8 節。摘要檔中的「事前規則套用結果」只是機械套用，判讀時請特別注意：E3 打亂後各窗的盛行率與時序窗不同（no-review 成本較高），E1 的固定 logistic 雖低於正式程序但仍高於 no-review（+9.1）。
3. 稿件參考文獻已修正的部分（Holm 的 DOI 無效已移除、Kapoor 改引 *Patterns* 2023 正式版、Zhou 第二作者為 Pan, J.、Zhai 補完整標題）若影響內文請一併檢查；`references.bib` 的 TODO：Holm 的期號與 JSTOR 連結無法自動查證；Zhai 另有一篇作者名單不同的同名會議論文，需決定引用哪一版。
4. `docs/project_tutorial.md` 改寫成 v3 口頭報告指南（T7 第 2 步）尚未做，內容屬於結果解讀，留給 Fable。
5. Fable 完成後，Opus 再做一次 T7 總驗證，把 push 前的變更摘要給 Lin 確認後才 push。

### 8.3 第二批執行紀錄（2026-11-26，Opus 5.5）

上面「交給 Fable 5.2 第二批的事項」第 1–4 項與最終數字稽核都已完成，改由 Opus 5.5 執行（原因見第 8 節開頭的分工變更）。commit 在 `research-v3` 分支，**尚未 push**。每個判斷的理由與審查問題在 `docs/batch2_method_decisions_zh.md`。

| 項目 | 結果 | 證據 |
| --- | --- | --- |
| 1. T5 判讀 | 稿件與報告繼續引用原正式目錄；`*_clean` 當存檔佐證。稿件第 8 節新增重跑說明，並明說 calibration intercept／slope 因不可逐位重現而不報告；Limitations 的 dirty worktree 條目已改寫 | `docs/manuscript_draft.md` 第 8 節；決策 D1 |
| 2. E1–E4 判讀 | 稿件新增 5.6 "Post hoc exploratory analyses"（三張表），摘要不放 E1–E4；4.6、5.2、5.3、表 6.1 註腳、Limitations 同步更新。報告第 7 節改寫為 E1–E4 判讀＋能說／不能說，第 8 節更新狀態，附錄 B 補出處 | 決策 D2–D7 |
| 2a. 讀正式驗證紀錄的新觀察 | logistic 校準雙胞胎在驗證段完全同分，視窗 0、3 由候選 ID 決定；RF 雙胞胎用不同亂數種子，校準與森林隨機性混在一起。已寫入稿件 5.2、5.6、Limitations 與報告 6.3、7.3 | `temporal_formal/validation_selection.csv`；`experiments/temporal_protocol.py:194`、`:220-228`；決策 D4 |
| 3. 參考文獻 | 稿件 2.3 節移除無效的 Holm DOI 連結；`references.bib` 兩個 TODO 改為決定：Holm 不列期號與連結（查不到可驗證來源），Zhai 引 arXiv 版 | `docs/references.bib`；決策 D8 |
| 4. 口頭報告指南 | `docs/project_tutorial.md` 整份改寫為 v3 版 | 決策 D11 |
| 5. 數字稽核 | 新增 `scripts/audit_report_numbers.py`（只讀）：361 項檢查全部通過，三份文件沒有未涵蓋的小數；故意改錯 3 個數字時都抓得到。順帶修正 3 個既有進位錯誤（視窗 2 Brier skill -0.056→-0.055、視窗 0 分數中位數 0.137→0.136、第 90 百分位 0.643→0.639） | 決策 D9、D10 |
| 驗證 | `pytest tests/ -q`：65 passed；`flake8 scripts/audit_report_numbers.py`：0 | 本次執行 |

**交給 Opus 的 T7 總驗證**

1. 全套重跑第 6 節 T1 的驗證指令，加上 `.venv\Scripts\python.exe scripts/audit_report_numbers.py`（應為 0 FAIL、0 uncovered）。之後若再修改稿件、報告或指南的數字，要同步更新這支腳本的檢查或 `ALLOWED` 清單。
2. `docs/review_simulated_zh.md` 第 44–45 行仍是舊的三個數字（第一批的模擬審稿紀錄，刻意不改寫）；push 前決定是否加一行勘誤。
3. push 前把變更摘要給 Lin 確認。

**需要 Lin 處理的事項**

- 把 `docs/batch2_method_decisions_zh.md` 交給外部審查（ChatGPT），尤其是文末 7 個問題。（2026-11-27 取消，改為 Claude 自我複核，見 7.0 最後一項。）
- 需要批次刪除、所以沒有動的檔案（都已被 `.gitignore` 排除或不影響研究）：根目錄與 `reports/` 的 `secom_processed.csv`（與 `data/` 那份相同；`utils.py` 把它們當備援路徑，刪前要先改 `utils.py`）、`research_v2_smoke/`、`results/research_v2_smoke/`、`results/` 根層 18 個舊 v2／SHAP 檔、`results/research_v3/` 下 `smoke`、`temporal_smoke`、`metrics_inference_*`、`claude_smoke_*` 等 smoke 目錄。
- push 之前：`research-v3` 分支會把 `HANDOFF.md`、`MEMORY.md`、`CLAUDE.md` 等內部筆記一起公開，請確認可以接受。

### 8.4 T7 總驗證（2026-11-26，Opus 5.5）

第二批完成後重新驗證兩輪，全部通過。Lin 看過變更摘要後同意，`research-v3` 已在 2026-11-26 以新分支 push（遠端 HEAD `0d2a6e1`）；`main` 未動。

| 檢查 | 第一輪（工作目錄） | 第二輪（乾淨 clone＋全新 `.venv`） |
| --- | --- | --- |
| `verify_secom_data.py` | 通過 | 通過 |
| `pytest tests/ -q` | 65 passed | 65 passed |
| `flake8 experiments`＋5 支新腳本 | 0 | 0 |
| 31 個結果目錄的 validator | 31 通過 | 31 通過 |
| `independent_recompute_v3.py .` | 1 項差異（已知：A4 前的 log loss 上界） | 同左 |
| `summarize_exploratory_results.py` 重新產生 | 與 commit 版相同 | 內容相同（只差換行：`docs/` 依 `.gitattributes` 以 LF 存放，腳本在 Windows 寫出 CRLF） |
| `audit_report_numbers.py` | 361／361，0 未涵蓋 | 361／361，0 未涵蓋 |

- 另外用一支不共用第二批程式的腳本，重算稿件 5.2、5.6 新增的數字（E1–E4 三張表、雙胞胎同分、種子公式、E3 盛行率與比值、三個進位更正），全部吻合。
- 8.3「交給 Opus 的 T7 總驗證」第 2 項的決定：`docs/review_simulated_zh.md` 加一行勘誤，原文不改寫。那三個值標為【確認】，公開後會誤導讀者。
- `independent_recompute_v3.py` 必須傳專案根目錄當參數（`python -B scripts/independent_recompute_v3.py .`）。

## 附：本次沒有讀到的內容總表

- `venv/`（18,942 檔，第三方套件）、兩個 `.git/` 的內部物件。
- `catboost_info/`、`.pytest_cache/`、`__pycache__/`（自動產生）。
- 所有 `logs.log`（PyCaret log，只看開頭與行數）。
- 所有 `.pkl` 模型檔（二進位）；`required_features.pkl` 有載入檢視。
- raw 資料與 `secom_processed.csv` 的逐列內容（只確認大小、表頭、列數）。
- smoke 輸出目錄與 `results/` 根層殘留檔的內容。
- v2、v3 的大型 CSV（predictions、threshold_sweep、feature_drift、sensitivity 等）只驗 checksum 或讀部分欄位。
- legacy PNG（只看了 `ORIG/reports/model_comparison_final.png`）。
- `tests/test_nested_protocol.py`、`tests/test_temporal_protocol.py` 的測試函式本體（讀了設定、fixture、測試名稱）。
- `ORIG` 中與 `CODEX` 不同的 `train_upgrade.py`、`scripts/0*.py`、`Dockerfile`、devcontainer 只看了差異前段。
- 本次沒有執行任何測試、lint 或實驗；「53 passed、flake8 0」來自 `CODEX/docs/clean_machine_verification_2026-07-14.md`，不是我重跑的結果。
