# CLAUDE.md

本資料夾（`D:\ai操作專題\AutoML_Semiconductor_Yield_forClaude`）是 SECOM 半導體良率專題第三代的專案根目錄。
**規格、現況、問題清單與製作計畫都在 `HANDOFF.md`，開始任何工作前先讀它。** 長期背景在 `MEMORY.md`。

## 來源資料夾（唯讀）

- `..\AutoML_Semiconductor_Yield_forCodex`：內容來源，不可修改、搬移、刪除。
- `..\AutoML_Semiconductor_Yield`：第一代，只供對照，不可修改。
- `..\Pneumonia_*`：另一個專題，不要讀也不要動。

## 技術堆疊

- CPython 3.9.x（正式研究只支援這個版本；runner 會檢查）。
- 依賴一律從 `requirements-lock.txt` 以 `--require-hashes` 安裝；不要升級版本。
- pandas 1.5.3、numpy 1.23.5、scikit-learn 1.2.2、imbalanced-learn 0.10.1、xgboost 1.7.6、lightgbm 3.3.5、catboost 1.2.2、shap 0.41.0、matplotlib 3.7.5、pytest 7.4.4、flake8 6.1.0。
- Streamlit 與 PyCaret 只屬於 legacy demo（`requirements-legacy.txt`），不進研究環境。

## 指令（在專案根目錄、PowerShell）

```powershell
.venv\Scripts\python.exe -m pip install --require-hashes -r requirements-lock.txt
.venv\Scripts\python.exe scripts/verify_secom_data.py
.venv\Scripts\python.exe -m pytest tests/ -q
.venv\Scripts\python.exe -m flake8 experiments --count --statistics
.venv\Scripts\python.exe run_temporal_experiment.py --results-dir results/research_v3/<new-dir>
.venv\Scripts\python.exe run_experiment.py --results-dir results/research_v3/<new-dir>
.venv\Scripts\python.exe run_research_v2.py --results-dir results/<new-dir>
.venv\Scripts\python.exe scripts/validate_research_outputs.py --results-dir <dir> --protocol <protocol>
```

- 一律用 `python -m ...`，不要直接呼叫 `Scripts\pytest.exe` 這類啟動器。
- pytest 必須在專案根目錄執行（測試用相對路徑讀 `data/`）。
- nested CV 正式執行約 2 小時，放背景跑。
- protocol 名稱：`temporal_primary`、`random_stratified_nested_cv_secondary`、`research_v2_repeated_holdout`。

## 硬性規定

- 禁止批次刪除：不用 `rm -rf`、`rm -r`、`Remove-Item -Recurse`、`del /s`、`rd /s`、`rmdir /s`。一次只刪一個路徑明確的檔案；需要批次刪除就停下來請使用者手動處理。
- 不修改任何含 `output_manifest.json` 的結果目錄（`results/research_v3/temporal_formal/`、`results/research_v3/formal/` 等）。新分析寫新目錄，先寫 config 再執行。
- 不捏造實驗數字、引用、DOI、期刊名稱。報告中的每個數字都要能指到一個 CSV 欄位。
- 不使用第一代或 `reports/` 內的 legacy 數字與圖作為研究結果。
- 不宣稱 production-ready、fab-ready、state-of-the-art、外部驗證或因果根因；SHAP、PSI 只描述關聯。
- 不在看過結果後更改 primary endpoint、成本係數或窗口設定；事後分析標為 exploratory。
- 使用者已同意 commit 與 push（2026-11-13）。每批 commit 前先列清單；push 只在全部驗證通過後進行，push 前給使用者看變更摘要。不 force push、不改寫歷史、不執行 `scripts/scheduled_push.ps1`。
- 改動 threshold、成本、ranking 指標或前處理時必須補測試。

## 慣例

- 對話、計畫、總結用繁體中文；程式碼、註解、commit message、README 用英文。`docs/` 內既有文件維持原語言。
- 做法以簡單、好維護、符合資工系大三程度為優先；不做無關的重構，不為了 lint 重寫 legacy 腳本。
- 協定層級：temporal 為 primary，nested CV 為 secondary，v2 為歷史 snapshot；三者的數字不合併、不互相比較。
- 專案相關的長期資訊寫進 `MEMORY.md`；最終回報時說明是否更新了它。
