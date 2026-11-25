# AGENTS.md

本文件供在此專案中工作的 AI 代理與開發者使用。**完整規則以 `CLAUDE.md` 為準**；現況、問題清單與製作計畫在 `HANDOFF.md`，長期背景在 `MEMORY.md`。開始工作前請先讀這三份。本檔只保留最重要的幾條，避免兩份規則各自過期。

## 絕對遵守的檔案刪除限制

禁止批量刪除文件或目錄。不要使用：`del /s`、`rd /s`、`rmdir /s`、`Remove-Item -Recurse`、`rm -rf`（包含 `rm -r`）。

需要刪除文件時，只能一次刪除一個明確路徑的文件，例如：

```powershell
Remove-Item "C:\path\to\file.txt"
```

如果需要批量刪除文件，應停止操作，並請用戶手動刪除。

## 研究定位

- 核心研究題目：Leakage-safe, cost-sensitive fail ranking for highly imbalanced semiconductor yield prediction on the public SECOM dataset。
- 定位是「誠實呈現負面結果的評估流程 benchmark」：不主張 production-ready、fab-ready、causal root cause、外部驗證，也不主張新演算法。
- 正式結果來源（三者的數字不合併、不互相比較）：
  - research v3 primary（時序驗證）：`run_temporal_experiment.py` + `config_temporal.yaml` → `results/research_v3/temporal_formal/`
  - research v3 secondary（random nested CV）：`run_experiment.py` + `config.yaml` → `results/research_v3/formal/`
  - research v2（歷史 snapshot）：`run_research_v2.py` + `config_research_v2.yaml` → `results/research_v2/`。其「最佳組合」是依 test 成本挑出的，數字偏樂觀，不可當作預期表現。
- 舊版 `reports/`、Streamlit demo 與第一代的任何數字都不是研究結果。

## 維護注意

- 不修改任何含 `output_manifest.json` 的結果目錄；新分析寫到新目錄。
- 不捏造實驗結果、引用、DOI 或期刊名稱；報告中的每個數字都要能指到一個 CSV 欄位。
- SHAP、PSI 只描述關聯，不是因果。
- 改動 threshold、成本、ranking 指標或前處理時必須補測試。
- 正式研究只用 CPython 3.9 與 `requirements-lock.txt`；指令見 `CLAUDE.md`。
