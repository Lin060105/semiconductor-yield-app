# 研究進度報告

> **歷史文件（停在 research v2，2026-06）。** 之後的變更：v2 的設定與入口已改名為 `config_research_v2.yaml`、`run_research_v2.py`；`config.yaml` 與 `run_experiment.py` 現在是 research v3 secondary（random nested CV）專用；research v3 的 primary 是 temporal 協定（`config_temporal.yaml`、`run_temporal_experiment.py`）。目前的正式結果以 `results/research_v3/temporal_formal/`（primary）與 `results/research_v3/formal/`（secondary）為準，v2 只當歷史 snapshot。最新狀態見 `docs/manuscript_draft.md` 與 `docs/project_report_zh.md`。

## 目前研究定位

本專案已從早期 Streamlit/PyCaret demo，收斂為以 public SECOM dataset 為基礎的研究型 benchmark：

> Leakage-safe, cost-sensitive fail ranking for highly imbalanced semiconductor yield prediction on the public SECOM dataset.

目前不主張 production-ready、fab-ready、causal root cause diagnosis，也不主張提出新演算法。主要價值是把 SECOM fail-ranking 的資料切分、preprocessing、threshold selection、成本敏感評估與可重現輸出整理成嚴謹 workflow。

## 已完成工作

- 建立 research_v2 設定檔（當時名為 `config.yaml`，現為 `config_research_v2.yaml`）。
- 建立 `experiments/` 模組，包含資料載入、leakage-safe preprocessing、模型建立、metrics 與 runner。
- 建立 research_v2 入口（當時名為 `run_experiment.py`，現為 `run_research_v2.py`）。
- 以 raw SECOM 檔案為研究輸入：
  - `data/secom_features.txt`
  - `data/secom_labels.txt`
- 產生當時（v2 階段）的正式研究結果於 `results/research_v2/`。
- 補上 repeated seeds、bootstrap confidence intervals、paired comparisons、ablation study、cost sensitivity 與 calibration output。
- Streamlit app 已標示 legacy demo model 與 research_v2 pipeline 不同。

## 正式結果摘要

以 `results/research_v2/` 為準（歷史 snapshot）：

> 注意：下列「最佳組合」是依 **test** 成本從 32 種模型與策略組合中挑出的（`experiments/research_runner.py` 以 test 的 `cost_score_mean` 排序），所以 recall 0.790、cost 1156.0 帶有挑選造成的樂觀偏差，不能當作預期表現。另外，這個組合 10 個 seed 中有 5 個選到門檻格點的下界 0.05（全部 320 次執行中有 153 次），表示格點下界常被碰到。

- Dataset：1567 samples、590 raw features、104 fails。
- Full run：10 seeds × 8 models × 4 imbalance strategies，共 320 successful runs。
- Default cost：`Cost = 100 * FN + 5 * FP`。
- Best mean test-cost setting：`random_forest + class_weight`。
- Mean selected threshold：0.075。
- Mean recall：0.790。
- Mean precision：0.109。
- Mean PR-AUC：0.177。
- Mean ROC-AUC：0.725。
- Mean cost score：1156.0。
- Mean recall at top 20% risk：0.448。

## 重要詮釋

- 固定 0.5 threshold 幾乎漏掉所有 fail；validation-selected threshold 是本研究的重要設計。
- 預設 high-recall policy 的 precision 很低，因此必須明確討論 overkill。
- 相對 logistic regression no-resampling baseline 的改善較有統計支持。
- 相對 random forest no-resampling baseline，cost 與 recall 改善未達 `p < 0.05`，只有 ROC-AUC improvement 在目前 paired test 下顯著。
- Cost-ratio sensitivity 顯示最佳模型與 threshold 會隨 FN:FP 假設改變。

## SHAP 狀態

目前 `results/research_v2/` 沒有正式 SHAP artifacts。舊版 `results/` 與 `reports/` 中的 SHAP 檔案不可當作 research_v2 正式結果。

若要納入 SHAP，需先重跑：

```powershell
python run_shap_analysis.py
```

並確認產物寫入 `results/research_v2/`，再更新 manuscript。即使納入，SHAP 也只能說明 model-associated diagnostic signals，不能宣稱 causal root cause。

## 下一步

1. 補齊可靠文獻回顧，尤其是 semiconductor yield prediction、SECOM benchmark、cost-sensitive learning、probability calibration 與 leakage-safe evaluation。
2. 產出 manuscript-ready figures。
3. 決定是否正式納入 SHAP；若納入，需重跑並測試 artifact。
4. 若要投稿期刊，需外部或時間切分驗證與真實成本模型。
