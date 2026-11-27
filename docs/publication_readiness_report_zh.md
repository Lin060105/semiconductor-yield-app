# 投稿成熟度評估與完善路線（research v3）

> **歷史文件（2026-07-14 的評估，寫於 2026-11 的乾淨重跑與探索性分析之前）。** 第七節「最務實的下一步」的前三項之後都已完成：稿件數字核對與參考文獻（`scripts/audit_report_numbers.py`、`docs/references.bib`）、乾淨 commit 重跑（`docs/clean_rerun_comparison_zh.md`）、固定模型的時序對照（探索性分析 E1，見 `docs/exploratory_results_summary.md`）。第 4 項的外部資料與成本訪談仍是 future work。文中的成熟度分數是當時的判斷，沒有重新評估。最新狀態見 `docs/project_report_zh.md` 第 8、9 節。

## 一、結論先行

這份專題現在已經從「一般機器學習課程專案」提升為一個可審查、可重跑、誠實呈現負面結果的研究型 benchmark。它最有價值的地方不是模型分數最高，而是把資料洩漏、時間外推、成本假設、review capacity、校準、統計推論與 artifact provenance 放在同一個流程內。

目前較適合的定位是：

- 研究方法、可重現性、負面結果或製造資料分析相關 workshop / short paper：成熟度約 82/100。
- 一般應用型 conference regular paper：成熟度約 70/100。
- 要求外部 fab 驗證或強演算法貢獻的期刊：目前不足，約 45/100。

這些分數是稿件成熟度判斷，不是錄取率預測。最大的限制不是寫作，而是 temporal primary 的效果弱、資料集只有 104 個 fail、沒有外部 fab 資料，以及正式執行時 Git worktree 為 dirty。

## 二、已成立的正式證據

兩套 research v3 正式結果均已通過 schema、provenance、raw-data hash 與 output manifest 驗證：

| 證據 | Temporal primary | Nested-CV secondary |
| --- | --- | --- |
| 正式目錄 | `results/research_v3/temporal_formal/` | `results/research_v3/formal/` |
| protocol | `temporal_primary` | `random_stratified_nested_cv_secondary` |
| manifest 檔案數 | 14 | 10 |
| config SHA-256 | `2b289979493f1938c683ed4bec9f37e09991c8919330defa249b7c34a230dff1` | `1a375635c060bb35827429dae6f4d06478148524e2953290dbeacd2b87a3e778` |
| Git SHA | `0f5af2c1c66c7349a14a1b2742806b2b7d43d647` | 同左 |
| 執行時 worktree | dirty | dirty |

執行環境與程式品質門檻：

- CPython 3.9.25 專案環境已建立。
- 完整 hashed lock 安裝成功，`pip check` 通過。
- 兩個官方 raw SECOM 檔案的大小與 SHA-256 驗證通過。
- `pytest tests/ -q`：53 passed。
- `flake8 experiments --count --statistics`：0。

因此，現在可以安全使用 v3 數字改稿；舊 research_v2 與 legacy Streamlit/PyCaret 結果不應再進入 v3 主稿。

## 三、具體研究評價

### 1. 研究問題與定位：8.5/10

優點：

- 問題被收斂為 leakage-safe、cost-sensitive fail ranking，不冒充新演算法。
- False negative、false positive、review capacity 與排名品質有明確對應。
- 將 temporal 外推設為 primary，比只做 random split 更符合實際風險。

不足：

- 「yield prediction」容易被審稿人理解成可直接部署的良率控制；稿中必須持續使用 benchmark / stress test / fail ranking 等較窄描述。
- 成本係數仍是研究情境，不是 fab 經濟資料。

### 2. 實驗設計與防洩漏：9/10

優點：

- raw data 起跑，先切分再 fit all-null/zero-variance filtering、imputation、feature selection、scaling。
- resampling 僅在 training partition；calibration 使用 training-only OOF scores。
- temporal validation 只在前一段 validation 選模型與 threshold，再評估未來 test。
- nested-CV 的 outer test 不參與 candidate 或 threshold 選擇。

不足：

- Temporal 僅四個 test windows；每窗 4 到 18 個 fail，threshold 指標很離散。
- Nested-CV 只有五個 outer folds、一個 repeat，修正推論的 power 很低。

### 3. 結果強度：5/10

Temporal primary 的主要數字：

- 四窗 mean AP：0.1069；pooled fail prevalence：0.0456。
- mean window recall：0.125；實際合併只抓到 35 個 fail 中的 2 個。
- mean precision：0.0278；合併為 2 TP、44 FP、33 FN。
- mean review rate：0.0619；合併 review rate 約 0.0600。
- 合併 false alarms per detected fail：22；number needed to inspect：23。
- mean cost per 1,000 wafers：4,593.1。
- 對 prevalence-only/no-review baseline 的 primary cost effect：+146.0，95% CI [-118.6, 474.6]，`p=0.341`；沒有成本改善證據。
- mean Brier score 0.0670，prevalence baseline 0.0446；差值 +0.0234，95% CI [0.0041, 0.0388]，Holm-adjusted `p=0.026`，方向較差。

Nested-CV secondary 的主要數字：

- cost/sample：selected procedure 3.526，pre-specified baseline 3.972。
- primary effect -0.446，95% CI [-1.252, 0.360]，`p=0.199`；方向較好但未獲支持。
- AP：0.194 對 0.136；top-20% recall：0.470 對 0.395，僅屬描述性較好。
- 所有 Holm-adjusted secondary `p=1.0`。
- 五個 outer folds 選出五個不同 candidate，顯示 selection instability。

評價：結果不夠支持「模型有效部署」，但很適合支持「random nested-CV 的樂觀方向無法直接外推到 temporal deployment-like setting」這個研究訊息。這是負面但有價值的發現，不能透過改寫把它變成正面模型論文。

### 4. 指標與統計：8/10

優點：

- AP 與 trapezoidal PR-AUC 分開。
- 有 prevalence baseline、Brier skill、log loss、gain/lift、top-k recall、review/cost 指標。
- Temporal 使用 moving-block bootstrap；nested-CV 使用 corrected resampled paired inference。
- Primary 與 secondary endpoint 分開，secondary 使用 Holm correction。

不足：

- Temporal log-loss 的 percentile CI 包含 0，但 bootstrap `p<0.05`，不應做二元顯著性宣稱；主稿已改為只說方向一致偏差。
- `false_alarms_per_detected_fail` 的四窗 mean 8.0 只來自唯一抓到 fail 的視窗；必須同步報 pooled ratio 22，否則容易誤導。
- 五 outer folds 的 CI 很寬，不能把不顯著解釋成等效。

### 5. 可重現性：9/10

優點：

- hashed lock、raw-data hashes、resolved configs、完整 package provenance、manifest、output schema 與 validator 都已存在。
- 正式目錄不需要再手工補檔；任何修改都會使 manifest 失效。
- manuscript assets 在 `docs/` 生成，不污染正式結果。

不足：

- 正式 run 記錄 `git_dirty=true`。雖然程式 SHA、config、package 與每個輸出 hash 都已保存，投稿 archival claim 仍以 clean-tag rerun 最理想。

### 6. 文獻與稿件呈現：8/10

目前已補入一手來源：cost-sensitive learning、ADASYN、balanced random forest、EasyEnsemble、probability calibration、corrected CV inference、moving-block bootstrap、Holm correction，以及 2023--2024 semiconductor/SECOM 研究。主稿也已加入 closest-work comparison、資料流程、hyperparameter、compatibility、統計表與五張正式圖。

仍需注意：

- 2024 的兩篇 semiconductor 來源屬 author preprint，稿中要明標 preprint，不能寫成已正式期刊驗證。
- 正式投稿前應依目標 venue 的格式轉成 BibTeX / CSL，逐項核對頁碼與作者拼寫。
- 不要用「prior work ignores leakage」這類無法由目前文獻矩陣證明的句子。

## 四、已完成的改稿項目

| 要求 | 狀態 | 實作 |
| --- | --- | --- |
| 只用 verified v3 CSV | 已完成 | 舊 v2 結果已移出主稿敘事。 |
| Temporal primary / nested secondary | 已完成 | 摘要、方法、結果、結論皆照此層級。 |
| 不以 outer-test winner 當 confirmatory best | 已完成 | 全文使用 selected procedure，並揭露五折五種 candidate。 |
| Hyperparameter / compatibility / split flow / cost definition | 已完成 | 已加入表格、Mermaid 與成本公式。 |
| Review rate / FP burden / cost/1,000 / AP baseline / lift / drift | 已完成 | 同時報 window mean 與 pooled burden。 |
| Effect / CI / raw p / Holm p | 已完成 | Temporal 與 nested-CV 各有統計表。 |
| 一手文獻 | 已完成第一輪 | 已更新 `docs/related_work_matrix.md`。 |
| Closest-work table | 已完成 | 已放入 Related Work。 |
| 五張 manuscript figures | 已完成 | PR、gain/lift、capacity utility、calibration、temporal drift。 |
| 限縮結論 | 已完成 | 明確排除 production、fab-wide、SOTA、causal claims。 |

## 五、還需要完善的內容與做法

### P0：做一次 clean-tag archival rerun

目的：消除 `git_dirty=true` 這個最容易被 reproducibility reviewer 指出的問題。

做法：

1. 先人工確認目前所有程式、config、測試與文件變更範圍。
2. 建立乾淨 commit 與固定 tag，不修改原本兩個 formal 目錄。
3. 將 clean rerun 寫到新目錄，例如 `temporal_formal_clean/` 與 `formal_clean/`。
4. 驗證 schema、manifest、raw hashes、config hashes 與 `git_dirty=false`。
5. 比對新舊 formal CSV；若結果完全一致，再決定是否將 clean 目錄升格為投稿來源。

不能做：直接修改、搬動或手工補檔到現有 formal 目錄。

### P1：新增「固定模型」temporal challenge

目的：分辨 temporal 失敗主要來自候選選擇不穩定，還是資料本身缺乏可外推訊號。

做法：

1. 在看 test labels 前預先指定 1--2 個簡單 candidate，例如 fixed logistic 與 fixed random forest。
2. 僅用歷史 training/validation 做 threshold 與 calibration 更新。
3. 與現有 selection procedure 使用相同四個 future windows、相同成本與 review cap。
4. 將比較標為新 exploratory analysis；不得回頭改 primary endpoint。
5. 產出 candidate stability、threshold drift、score drift 與 error counts。

判斷標準：如果固定簡單模型也失敗，論點偏向資料/概念漂移；如果固定模型較穩，則說明 automated selection variance 是主要問題之一。

### P1：取得外部或第二資料來源

目的：提升 regular paper / journal 的外部效度。

優先順序：

1. 有時間戳、失敗標籤與可合法發表的另一批 semiconductor process data。
2. 另一個公開 semiconductor tabular failure dataset。
3. 若只能使用 SECOM，至少做 protocol sensitivity，而不要宣稱 external validation。

外部資料必須先寫 data card：資料來源、授權、樣本單位、label 定義、時間範圍、missingness、fail prevalence、是否與 SECOM feature space 可比。不能將 wafer-map image dataset 當成同一任務直接合併比較。

### P1：把成本假設升級為可辯護情境

目的：避免 100/2/5 看起來像任意數字。

做法：

1. 訪談 domain expert 或使用可引用的製造決策假設，定義 escape、review、overkill 的相對量級。
2. 不要求公開商業機密；可用低、中、高三組相對成本。
3. 預先指定主要情境，其餘做 sensitivity。
4. 同時報 action counts，讓讀者不依賴成本係數也能判讀。

### P2：擴充 temporal robustness，而非追求更漂亮數字

可做項目：

- 改變 window size 與 step size，明確標記 test overlap 與相依性。
- 比較 expanding 與 rolling training windows。
- 比較 calibration：none、sigmoid；isotonic 只有在 validation positives 足夠時才允許。
- 報 threshold boundary hit、candidate frequency、score quantile drift。
- 做 lower/higher escape、review、overkill cost sensitivity。

所有新增分析都要放新結果目錄、先寫 config、再跑 test，不得覆蓋已驗證 formal outputs。

### P2：完成投稿格式與可讀性 QA

做法：

1. 依目標 venue 壓縮字數，保留 temporal 負面結果、成本公式、統計表與主要圖。
2. 將完整 hyperparameter、compatibility、sensitivity 放附錄。
3. 用 BibTeX 管理 references，檢查 DOI、作者、年份、頁碼。
4. 請未參與專案者只看 manuscript，測試他是否能回答：primary endpoint 是什麼、比較對象是誰、模型何時選、threshold 何時選、test 是否只用一次。

## 六、可直接使用的 prompts

### Prompt A：Clean archival rerun

```text
你正在維護本專案（在專案根目錄執行）。先完整閱讀 CLAUDE.md 與 HANDOFF.md。

目標：為 research v3 建立 clean-tag archival rerun，不修改或刪除既有
results/research_v3/formal/ 與 results/research_v3/temporal_formal/ 中任何檔案。

要求：
1. 先檢查 git status、測試、flake8、raw SECOM hashes、Python 3.9 與 lock environment。
2. 不得自行 commit、tag 或 push；先列出需要使用者授權的版本控制動作。
3. 建立兩份新 config，只將 output dir 改成 formal_clean 與 temporal_formal_clean；其他研究參數不可改。
4. 只有在 git worktree clean 且使用者確認 commit/tag 後才執行正式 run。
5. 跑完後使用 scripts/validate_research_outputs.py 驗證兩個新目錄。
6. 比對 clean 與現有 formal CSV 的 schema、row counts、candidate selections、metrics 與 inference；列出所有差異，不可自動覆蓋。
7. 嚴禁批量刪除；不得修改 manifest-covered output。

輸出：clean rerun checklist、驗證 JSON、差異報告，以及是否可升格為投稿正式來源的結論。
```

### Prompt B：Fixed-model temporal challenge

```text
先讀 AGENTS.md、config_temporal.yaml、experiments/temporal_protocol.py、
docs/manuscript_draft.md 與已驗證 temporal CSV。

目標：新增一個預先指定、exploratory 的 fixed-model temporal challenge，判斷
temporal degradation 是否主要來自 selection instability。

限制：
- 不改現有 temporal primary endpoint、formal outputs 或 manuscript 主結論。
- 使用相同四個 temporal windows、相同 100/2/5 cost、20% review cap 與 leakage-safe preprocessing。
- 至少包含 fixed logistic regression 與 fixed random forest；candidate 與 hyperparameters 必須在 test 前固定。
- calibration 與 threshold 只能用歷史 training/validation 資料。
- 新結果寫入獨立 results/research_v3/temporal_fixed_exploratory/。
- 補測試：no future-label access、row uniqueness、threshold provenance、manifest validation。

報告：逐窗 TP/FP/FN、recall、precision、AP、review rate、FP per detected fail、cost/1,000、Brier/log loss、threshold drift；再與 selection procedure 做描述性配對差，不宣稱新的 confirmatory finding。
```

### Prompt C：外部驗證設計

```text
針對本專題設計一份「尚未執行」的 external validation protocol。不要捏造或模擬外部資料。

先根據 docs/manuscript_draft.md 整理目前 SECOM 任務定義，再提出：
1. 外部資料的最低必要欄位、樣本單位、label、timestamp、授權與 metadata。
2. 若 feature space 不同，哪些 workflow 元件可以比較，哪些模型數字不能直接比較。
3. 預註冊 primary endpoint、baseline、cost scenarios、review capacities 與 missing-data policy。
4. 完全 held-out site/time evaluation、calibration transfer、threshold transfer 與 domain-shift diagnostics。
5. 最小可接受 fail 數與不確定性報告方式；不得把 power calculation 寫成已有樣本。
6. data card、model card、error analysis 與 release checklist。

輸出一份繁體中文 protocol 文件；所有待取得資訊標記為 TODO，不可虛構 fab 或經濟數字。
```

### Prompt D：模擬審稿與逐項修稿

```text
以嚴格的 semiconductor manufacturing ML reviewer 身分審查
docs/manuscript_draft.md。只使用兩套已驗證 research_v3 CSV 與 manifest；不得引用
research_v2 或 legacy reports。

請依重要性列出：
- fatal flaws
- major revisions
- minor revisions
- claims that overreach the evidence
- table/figure inconsistencies
- statistical interpretation risks
- reproducibility gaps

每項必須包含：稿件原句或章節、為何是問題、可接受的修改方式、修改後英文範例。
特別核對 temporal primary 與 nested secondary 的層級、effect/CI/p-value、
pooled versus mean operational ratios、AP baseline、dirty-worktree limitation、
以及是否誤用 best/SOTA/production/causal 語言。

最後給出 reject / weak reject / borderline / weak accept 的模擬判斷與理由；
不得把模擬判斷描述成真實期刊結果。
```

## 七、最務實的下一步

如果目標是近期完成畢業專題或 workshop 投稿，建議順序是：

1. 完成 manuscript consistency QA 與引用格式。
2. 做 clean-tag archival rerun，消除 dirty-worktree 限制。
3. 加一個 fixed-model temporal exploratory challenge，釐清 selection instability。
4. 將外部資料與 domain cost elicitation列為 future work，不要用合成資料假裝外部驗證。

如果目標是 regular paper 或期刊，真正能提升證據層級的是第二個時間序列或外部 fab 資料，而不是再增加更多模型。
