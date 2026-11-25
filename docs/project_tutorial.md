# 半導體良率預測專案：入門教學手冊

這份手冊用入門方式說明這個專案在做什麼。比較精確的說法是：我們在 public SECOM dataset 上建立一個研究型 fail-ranking benchmark workflow。它讀取匿名 sensor 數據，評估哪些 wafer 比較可能會 Fail，並檢查這個排序與 threshold 選擇流程是否避免資料洩漏。

請注意：這不是已可上線的晶圓廠決策系統，也不是製程根因診斷工具。SECOM 資料小、feature 匿名，而且沒有外部 fab 驗證；因此本專案的重點是嚴謹評估流程，不是宣稱可直接部署。

> **版本提醒：** 本手冊的結果章節仍以 research v2（歷史 snapshot）為例。目前的正式結果是 research v3：primary 為時序驗證（`run_temporal_experiment.py`、`results/research_v3/temporal_formal/`），secondary 為 random nested CV（`run_experiment.py`、`results/research_v3/formal/`）。v3 的結果是負面的（時序驗證下模型沒有比「完全不 review」便宜），講解請以 `docs/project_report_zh.md` 為準。

## 1. 基礎環境與 Git 時光機

### 什麼是終端機？

終端機就是你用文字指揮電腦的地方。

平常你用滑鼠點資料夾、開軟體；終端機則是直接打指令。例如：

```powershell
conda run -n semiconductor_env python -m pytest tests -v
```

這句話的意思是：「請用 `semiconductor_env` 這個 Python 環境，去跑測試。」

你可以把終端機想成一張明確的工作指令。只要把指令寫清楚，電腦就會依序執行。

### 什麼是 Python？

Python 是一種程式語言。這個專案用 Python 讀資料、訓練 AI 模型、畫圖、產生報表。

如果 Excel 適合人工檢視與小規模整理，Python 則更適合自動化流程：一次處理多份表格、重複訓練多個模型，並把結果輸出成 CSV 和圖片。

### 什麼是 Git 與 GitHub？

Git 是「專案時光機」。它可以記錄每次改了哪些檔案，讓你之後可以回頭看，甚至回到舊版本。

GitHub 是「把這台時光機放到雲端」。你可以把本機專案推到 GitHub，讓教授、同學或 CI 系統都看得到。

用遊戲存檔來比喻：

| Git 指令 | 遊戲存檔比喻 | 白話意思 |
| --- | --- | --- |
| `git add` | 把目前物品放進存檔清單 | 告訴 Git 哪些檔案要被記錄 |
| `git commit` | 建立一個正式存檔點 | 真的存一版，附上說明 |
| `git push` | 把存檔上傳雲端 | 把本機版本送到 GitHub |

常見流程：

```powershell
git status
git add docs/manuscript_draft.md docs/project_tutorial.md
git commit -m "Add cost-sensitive yield experiment report"
git push
```

### 什麼是 CI pipeline？

CI 是 Continuous Integration，中文常叫「持續整合」。

你可以把 CI 想成 GitHub 上的自動助教。你一 push，它就自動幫你跑（完整步驟見 `.github/workflows/ci.yaml`）：

```powershell
python -m pip install --require-hashes -r requirements-lock.txt
python scripts/verify_secom_data.py
flake8 experiments --count --statistics
pytest tests/ -q
python run_experiment.py --smoke-test --results-dir results/research_v3/ci_smoke
```

`flake8` 像是檢查作文格式的助教，看程式有沒有明顯語法或風格問題。`pytest` 像是小考，確認重要功能沒有壞掉。

GitHub Actions 是 GitHub 內建的 CI 工具。這個專案的 CI 設定在：

```text
.github/workflows/ci.yaml
```

## 2. 半導體資料集大解密

### 什麼是 SECOM 資料集？

SECOM 是一個半導體製程資料集。它收集很多 wafer 在製程中的 sensor 量測值，最後標記這片 wafer 是 Pass 還是 Fail。

你可以想像一間晶圓廠有很多機台，每台機台上有很多溫度計、壓力計、流量計。SECOM 的 features 就像這些儀表板讀數。

### 什麼是特徵 Features？

Feature 就是 AI 模型拿來判斷的線索。

例如你要判斷一個人是不是感冒，可能會看：

- 體溫
- 咳嗽頻率
- 喉嚨痛程度
- 睡眠時間

在半導體資料裡，feature 可能是某個 sensor 的量測值。research_v2 pipeline（v3 也一樣）從 590 個 raw anonymous sensor features 開始，再在每個 training split 內做 filtering、imputation、feature selection 與 scaling。

### 為什麼 1567 筆資料裡只有 104 個 Fail？

因為真實工廠本來就希望大多數產品都能通過檢查。

這個資料集有：

| 類別 | 數量 |
| --- | ---: |
| Pass | 1463 |
| Fail | 104 |
| 總數 | 1567 |
| Fail 比例 | 6.64% |

這代表 Fail 是少數事件；也正因如此，模型容易忽略 Fail 類別。

### 什麼是不平衡學習？

不平衡學習就是：資料裡某一類特別少，模型很容易忽略它。

想像 100 題題庫中有 94 題答案都是 A，只有 6 題答案是 B。模型可能傾向永遠回答 A，分數看起來很高，但它其實沒有學會辨認少數類別 B。

在這個專案裡：

- Pass 很多
- Fail 很少
- 但 Fail 最重要

所以我們不能只看 Accuracy。

### SMOTE 是怎麼無中生有生出假數據的？

SMOTE 是一種幫少數類補資料的方法。

它不是亂掰資料，而是找兩個真實 Fail 樣本，在它們中間插出一個新的「合成 Fail」。

生活比喻：假設班上只有 3 個左撇子，老師想研究左撇子寫字姿勢，但樣本太少。SMOTE 就像根據幾位左撇子的共同特徵，模擬出一些合理的左撇子練習樣本，讓模型不要只記得右撇子。

要注意：SMOTE 只能在 Train set 做，不能偷看 Validation 或 Test。否則就像考前偷看答案，實驗會不公平。

## 3. 核心 AI 模型白話文解析

### 什麼是決策樹？

決策樹像一連串「是/否問題」。

例如醫生問診：

```text
有發燒嗎？
如果有，咳嗽嚴重嗎？
如果嚴重，可能是感染。
如果不嚴重，再看喉嚨痛不痛。
```

半導體模型也是類似：

```text
feature_60 是否超過某個值？
feature_104 是否偏低？
feature_21 是否異常？
```

一步一步問下去，最後判斷 Pass 或 Fail。

### 什麼是隨機森林？

隨機森林就是很多棵決策樹一起投票。

一棵樹可能會看錯，就像一位同學可能猜錯題目。但如果請 120 位同學各自用不同角度判斷，最後投票，通常會比單一同學穩定。

在 `research_v2`（歷史 snapshot）結果中，預設 `100:5` 成本設定下的最低平均 test cost 組合是：

```text
Random Forest + class_weight
```

它的意思是：用很多決策樹投票，而且在訓練時告訴模型「Fail 比 Pass 更重要，不要忽略 Fail」。

### 什麼是 XGBoost 跟 LightGBM？

XGBoost 和 LightGBM 都是強化版的樹模型。它們不是一次種一整片森林，而是一棵一棵修正錯誤。

比喻成寫作文：

1. 第一版先寫。
2. 老師圈出錯字和邏輯問題。
3. 第二版專門修第一版錯的地方。
4. 第三版再修第二版還沒修好的地方。

XGBoost 和 LightGBM 在表格資料上很強，因為它們很會處理「很多欄位、欄位之間關係複雜、不是圖片也不是文字」的資料。半導體 sensor 表格正是這種類型。

### 什麼是 CatBoost？

CatBoost 也是 boosting 類模型。它原本特別擅長處理類別型欄位，但在一般表格資料上也常有不錯表現。

在這個專案裡，CatBoost 是比較對象之一，用來讓 benchmark 涵蓋不同模型家族。這不能證明結果已經是 state of the art，只能讓比較比單一模型更完整。

### 什麼是 Isolation Forest？

Isolation Forest 中文可以叫「孤立森林」。

它的想法是：異常點通常比較容易被孤立。

想像多數樣本的數值都落在相近範圍，只有少數樣本明顯偏離。Isolation Forest 會在資料空間中反覆切分，觀察哪些點很快就被單獨分出來；越快被孤立的點，越像異常。

在半導體裡，Fail wafer 可能不像一般 Pass wafer，所以 Isolation Forest 可以當異常偵測基準。

## 4. 工業界指標與 SHAP 到底在畫什麼

### 為什麼 Accuracy 是大陷阱？

因為 Pass 太多。

如果 100 片 wafer 裡 94 片 Pass、6 片 Fail，一個模型永遠猜 Pass，也有 94% Accuracy。聽起來很強，但它抓不到任何 Fail。

在晶圓廠，這種模型風險很高：它看似有很高 Accuracy，但真正需要攔下的 Fail 可能全部被放行。

### FN 跟 FP 差在哪？

| 名稱 | 白話 | 工廠意義 |
| --- | --- | --- |
| FN, False Negative | 壞品被判成好品 | Escape，壞品流出 |
| FP, False Positive | 好品被判成壞品 | Overkill，好品被多檢查或誤攔 |

這個專案設定：

```text
Cost = 100 * FN + 5 * FP
```

意思是漏掉一個 Fail 的成本很高，等於誤攔二十個 Pass。

### 本次最佳模型結果怎麼看？

最佳平均成本模型是：

```text
Random Forest + class_weight
```

10 個 seeds 的平均結果：

| 指標 | 數值 |
| --- | ---: |
| ROC-AUC | 0.725 |
| PR-AUC | 0.177 |
| Recall | 0.790 |
| Precision | 0.109 |
| Cost Score | 1156.0 |
| False Negative Rate | 0.210 |
| Recall@Top-20% | 0.448 |

這代表模型平均抓到約 79.0% 的 Fail，但 precision 只有約 10.9%，也就是會誤攔不少 Pass。這不是 bug，而是成本設定下的選擇；但這個成本設定只是研究假設，不是晶圓廠已核准的真實營運成本。

> 重要限制：這個「最佳組合」是依 **test** 成本從 32 種組合中挑出來的，所以 Recall 0.790、Cost 1156.0 偏樂觀，不能當作模型的預期表現。research v3 改成只用 validation（或 inner CV）選模，就是為了修正這個問題。

### 什麼是 Fail Ranking？

Fail Ranking 就是把 wafer 依照「模型覺得它像 Fail 的程度」排序。

想像醫院急診檢傷分類，不是所有病人同時處理，而是先處理最危急的人。Fail Ranking 也是這個概念：工程師時間有限，就先看最可疑的 wafer。

本次結果：

| Ranking 指標 | 平均抓到的 Fail |
| --- | ---: |
| Recall@Top-5% | 12.86% |
| Recall@Top-10% | 24.76% |
| Recall@Top-20% | 44.76% |

意思是如果只檢查風險最高的前 20% wafer，平均能抓到 44.76% 的 Fail。這可作為研究型 review prioritization 指標，但不足以支持自動放行或自動攔檢。

### 什麼是 SHAP？

SHAP 是一種解釋模型的方法。它會問：

```text
這個 feature 對模型判斷 Fail 風險，到底是推高還是拉低？
```

用生活比喻：你考試考不好，老師不只告訴你「你考 60 分」，還把原因拆開：

- 粗心扣 10 分
- 公式不熟扣 20 分
- 單位忘記寫扣 5 分

SHAP 對 AI 模型做類似的拆分。

目前正式 `results/research_v2/` 中沒有 SHAP artifacts，因此不要在正式研究稿裡報告 SHAP ranking、SHAP 穩定度或局部解釋。舊版 `reports/` 或 `results/` 裡若有 SHAP 圖，只能視為 legacy demo 或 exploratory artifact。

即使未來重跑 `run_shap_analysis.py` 並把 artifact 寫入 `results/research_v2/`，SHAP 也只能說明「模型分數和匿名 feature 的關聯」，不能說明真正的製程根因。

## 5. 上台 Demo 與解說指南

### 明天怎麼展示？

先確認測試：

```powershell
conda run -n semiconductor_env python -m pytest tests -v
```

再確認 lint：

```powershell
.venv\Scripts\python.exe -m flake8 experiments --count --select=E9,F63,F7,F82 --show-source --statistics
.venv\Scripts\python.exe -m flake8 experiments --count --statistics
```

展示完整實驗可重跑（輸出目錄已存在時，runner 會拒絕覆寫，所以要用 `--results-dir` 指到新目錄）：

```powershell
.venv\Scripts\python.exe run_temporal_experiment.py --results-dir results/research_v3/<new-dir>   # v3 primary，約 2 分鐘
.venv\Scripts\python.exe run_research_v2.py --results-dir results/<new-dir>                       # v2 歷史 snapshot，約 20 分鐘
```

如果時間不夠，不一定要現場重跑全量實驗。你可以直接展示已產出的檔案：

```text
results/research_v3/temporal_formal/temporal_test_metrics.csv
results/research_v3/temporal_formal/statistical_inference.csv
results/research_v3/formal/statistical_inference.csv
results/research_v2/best_model_summary.csv
results/research_v2/paper_results_summary.md
docs/manuscript_draft.md
docs/project_report_zh.md
```

啟動 Streamlit App：

```powershell
conda run -n semiconductor_env streamlit run app.py
```

如果這個指令因環境路徑問題失敗，可以改用：

```powershell
streamlit run app.py
```

### Demo 解說順序

1. 先說問題：半導體 Fail 很少，但漏掉 Fail 很貴。
2. 再說資料：1567 筆資料，只有 104 筆 Fail，Fail rate 6.64%。
3. 再說防洩漏：Train/Val/Test = 60/20/20，所有 preprocessing 只 fit train。
4. 再說模型：比較 8 類模型、4 種不平衡策略、10 個 seeds。
5. 再說成本：`Cost = 100 * FN + 5 * FP`，因為 Escape 比 Overkill 貴。
6. 再說結果：v2 預設成本下最低平均 test cost 是 Random Forest + class_weight，Recall 0.790，Cost 1156.0，Precision 0.109；但這是依 test 成本挑出來的，偏樂觀。v3 時序驗證（primary）下，選到的程序沒有比完全不 review 便宜。
7. 最後說限制：SECOM 很小、feature 匿名、沒有外部驗證；SHAP 目前不是正式 research_v2 結果，即使未來加入也不是因果根因。

### 如果教授問：為什麼模型仍會誤攔良品？

你可以這樣回答：

「因為這個專案不是把 FP 和 FN 當成同樣嚴重。我們在研究設定中把漏檢 Fail 的成本設成 100，把誤攔 Pass 的成本設成 5。也就是說，一個壞品逃出去的 Escape Cost，大約等於二十個好品被多檢查。模型選到比較低的 threshold，是刻意偏保守：它願意多攔一些可疑 wafer，換取更少壞品流出。但這只是 scenario analysis，真實晶圓廠需要用自己的成本資料重新核准。」

更短版本：

「這不是模型任意誤攔，而是成本敏感 threshold policy。在這個研究假設下 Escape 比 Overkill 貴很多，所以模型寧願多檢查一些，也不要讓壞品流出；但真實成本必須另外驗證。」

### 一句話總結這個專案

這個專案不是單純追求 Accuracy，也不是已可部署的晶圓廠決策系統；它目前最可防守的定位是 leakage-safe、cost-sensitive、可重現的 SECOM fail-ranking benchmark workflow。
