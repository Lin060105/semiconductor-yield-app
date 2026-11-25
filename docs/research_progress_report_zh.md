# 研究進度報告

## 目前研究定位

本專案已從早期 Streamlit/PyCaret demo，收斂為以 public SECOM dataset 為基礎的研究型 benchmark：

> Leakage-safe, cost-sensitive fail ranking for highly imbalanced semiconductor yield prediction on the public SECOM dataset.

目前不主張 production-ready、fab-ready、causal root cause diagnosis，也不主張提出新演算法。主要價值是把 SECOM fail-ranking 的資料切分、preprocessing、threshold selection、成本敏感評估與可重現輸出整理成嚴謹 workflow。

## 已完成工作

- 建立 `config.yaml` 作為 research_v2 設定來源。
- 建立 `experiments/` 模組，包含資料載入、leakage-safe preprocessing、模型建立、metrics 與 runner。
- 建立 `run_experiment.py` 作為正式研究入口。
- 以 raw SECOM 檔案為研究輸入：
  - `data/secom_features.txt`
  - `data/secom_labels.txt`
- 產生正式研究結果於 `results/research_v2/`。
- 補上 repeated seeds、bootstrap confidence intervals、paired comparisons、ablation study、cost sensitivity 與 calibration output。
- Streamlit app 已標示 legacy demo model 與 research_v2 pipeline 不同。

## 正式結果摘要

以 `results/research_v2/` 為準：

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
