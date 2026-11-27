# Research v3 Reviewer Response Risk Register

> **歷史文件（2026-07-14 的清單，寫於 2026-11 的乾淨重跑與探索性分析之前）。** 各節「仍需補強」中，以下部分之後已完成：第 9 節的乾淨重跑（`docs/clean_rerun_comparison_zh.md`）；第 2、4、5 節提到的固定模型時序對照（探索性分析 E1，見稿件 5.6 節）；第 8 節的逐窗 TP/FP/FN（稿件 5.1 節的表）。其餘項目（第二個資料集、成本係數的來源、製程中繼資料、系統化文獻搜尋等）仍未做。最新狀態見 `docs/project_report_zh.md` 第 8、9 節。

本文件整理最可能出現的審稿問題、目前可用證據與仍需補強的部分。它不是預先撰寫的辯解，而是用來避免稿件做出超過證據的宣稱。

## 1. 只有一個小型公開資料集

**可能問題：** SECOM 只有 1,567 rows、104 fails，為何能代表 semiconductor yield prediction？

**目前回答：** 本文只主張 public-SECOM benchmark 與 evaluation workflow。Temporal primary 也是同一資料集的內部時間外推，不是 external validation。

**仍需補強：** 第二個具 timestamp 與 fail label 的合法資料來源。沒有外部資料前，不得使用 fab-general、cross-fab 或 deployment-ready 語言。

## 2. Temporal 結果太差，研究價值在哪裡？

**可能問題：** 四窗只抓到 35 個 fail 中的 2 個，為何值得投稿？

**目前回答：** 研究訊息是 random nested-CV 的有利描述方向無法直接轉化為穩健 future-window action。Temporal cost primary 不受支持、calibration 變差、candidate/threshold 隨窗改變，合在一起構成可重現的負面 stress test。

**仍需補強：** Fixed-model temporal challenge、rolling/expanding sensitivity 與第二資料來源。不能透過增加模型或改寫隱藏失敗。

## 3. 成本係數是否任意？

**可能問題：** `escape=100`、`review=2`、`overkill=5` 有何 fab 依據？

**目前回答：** 這是預先寫入 config 的 scenario units。稿件同時報 TP/FP/FN、review rate、FP burden 與 cost sensitivity，不把它當貨幣或真實 ROI。

**仍需補強：** Domain expert elicitation 或可引用的相對成本範圍；預先指定 primary scenario，其餘做 sensitivity。

## 4. 為何 temporal 與 nested-CV 使用不同搜尋空間？

**可能問題：** Temporal 只有 logistic/random forest，nested-CV 另含 XGBoost，是否刻意讓 primary 較差？

**目前回答：** Temporal protocol 是較小、deployment-like 的預先指定 stress test；nested-CV 是較廣的 secondary model-selection benchmark。兩者不合併，也不做同值比較。

**仍需補強：** 在不改 primary 的前提下，新增 exploratory fixed XGBoost 或完全固定模型 challenge，並說明這是 post-primary sensitivity。

## 5. Candidate selection 不穩定

**可能問題：** 五個 outer folds 選出五個不同 candidate，是否代表 AutoML selection 只是噪音？

**目前回答：** 主稿將 selection algorithm 當作 procedure，沒有宣稱某一 candidate 是 best。Selection instability 本身是重要 secondary finding。

**仍需補強：** 報 candidate frequency、threshold dispersion、rank stability；使用 fixed-model temporal challenge 分離 selection variance 與 data drift。

## 6. Nested-CV 統計 power 太低

**可能問題：** 只有五個 paired outer-fold results，CI 很寬，`p>0.05` 幾乎沒有資訊。

**目前回答：** 使用 corrected resampled paired inference，不把 folds 當 iid；報 effect 與 CI，不將不顯著解釋為等效。Nested-CV 被明確降為 secondary evidence。

**仍需補強：** 預先指定更多 repeats 或外部 dataset，但不可在看過結果後把新的分析冒充原 primary。

## 7. Calibration 比 prevalence baseline 更差

**可能問題：** 如果 Brier 與 log loss 都較差，fail scores 能否當風險機率？

**目前回答：** 不能。稿件將 score 用於 ranking 與 threshold action，同時明說它不是 deployment-ready probability。Temporal Brier secondary 的較差方向有 adjusted support。

**仍需補強：** 評估 calibration transfer、rolling recalibration 與 uncertainty；validation positives 不足時不得使用高方差 calibrator。

## 8. Mean 與 pooled operational ratios 是否選擇性呈現？

**可能問題：** Aggregate CSV 顯示 FP per detected fail=8，為何正文又報 22？

**目前回答：** 8 只來自唯一 TP>0 的 window，前三窗比值 undefined；22 是四個 non-overlapping tests 的 pooled `44 FP / 2 TP`。兩者均揭露並說明 denominator。

**仍需補強：** 投稿表格保留逐窗 TP/FP/FN，避免讀者只看到一個 skip-NA mean。

## 9. Formal run 的 Git worktree 是 dirty

**可能問題：** 如何確定 run 對應到可取得的程式狀態？

**目前回答：** Provenance 保存 Git SHA、dirty flag、resolved-config hash、完整 package versions、raw-data hashes，以及所有 output checksums；正式目錄均通過 validator。

**仍需補強：** 從 clean commit/tag 寫入全新目錄重跑並比對 CSV。不得修改現有 manifest-covered outputs。

## 10. Feature drift 與 SHAP 是否被誤當成根因？

**可能問題：** PSI 高或 feature attribution 排名前列是否能指出製程 root cause？

**目前回答：** 不能。SECOM features 匿名，PSI 只描述 distribution shift；主稿不報正式 SHAP 結果，也排除 causal claim。

**仍需補強：** 只有取得 tool/chamber/recipe metadata、時間對齊與 domain validation 後，才可能討論可操作的 process association；因果仍需額外設計。

## 11. Related work 是否完整？

**可能問題：** 只引用少量 SECOM preprints，是否忽略 semiconductor yield literature？

**目前回答：** 已有 dataset、semiconductor data engineering、2023 online failure analysis、2024 rare-class與 xAutoML author manuscripts，以及 imbalance、cost、calibration、PR evaluation、leakage、inference 的一手來源。

**仍需補強：** 依目標 venue 做系統化 database search，記錄 query、日期、納入/排除準則；2024 preprints 必須明確標示版本狀態。

## 12. 最安全的核心宣稱

可使用：

> This study contributes a reproducible, leakage-safe SECOM benchmark in which a deployment-like temporal protocol is primary and a random nested-CV analysis is secondary. The temporal stress test did not demonstrate cost benefit and exposed weak detection and calibration under shift.

不可使用：

- state-of-the-art semiconductor yield prediction
- best model for semiconductor manufacturing
- production-ready or fab-ready decision support
- externally validated policy
- causal root-cause diagnosis
- statistically proven equivalence after non-significant tests
