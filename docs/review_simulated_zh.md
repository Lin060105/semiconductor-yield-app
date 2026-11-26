# F1 模擬審稿報告：`docs/manuscript_draft.md`（research v3）

- 日期：2026-11-16。審稿者：Claude（Fable 5.2），以「半導體製造 ML 領域的嚴格審稿人」角度撰寫。
- 這是**模擬**審稿，不是任何期刊的真實意見。
- 依據：只使用兩套已驗證的正式結果 `results/research_v3/temporal_formal/` 與 `results/research_v3/formal/`（來源位於 `..\AutoML_Semiconductor_Yield_forCodex`），以及 `experiments/` 的程式。沒有使用 research_v2 或 legacy 數字。
- 標示：**【確認】** = 我從 CSV 或程式直接讀到或算出；**【推測】** = 我的判斷。
- 修訂狀態：標「F2 已改」的項目已反映在本資料夾的 `docs/manuscript_draft.md`；標「待 T6」的要等新分析；標「待決定」的需要 Lin 或後續判斷。

## 總評

稿件最大的優點是誠實：primary 結果是負面的，稿件沒有掩飾。防洩漏設計、endpoint 階層、provenance 都比一般學生專題嚴謹，主要數字我逐一對過 CSV，沒有發現抄錯。

主要弱點有三個：(1) 稿件的核心敘事「隨機切分看起來有用、時序切分失敗」其實同時改了四件事，不能歸因於切分方式；(2) 「時序漂移造成校準變差」的說法，有一大部分來自選模規則本身，而不是漂移；(3) calibrator 的實作與稿件描述不符，而且資料顯示它把分數壓成幾乎常數。這三點都不需要重跑正式實驗就能在文字上修正，但第 1、3 點要靠新的 exploratory 分析才能補上證據。

模擬判定：以 regular paper 審，**weak reject**（證據只有單一小資料集、35 個時序測試 fail，且核心對比有混淆）；以 negative-result／reproducibility 取向的 workshop 或 short paper 審，修完 M1–M4 後為 **borderline 到 weak accept**。

## 致命問題

沒有發現會讓結果作廢的錯誤（沒有資料洩漏、沒有數字造假、沒有 test 標籤參與選擇的證據）。以下 M1–M3 若不處理，會讓「主要結論」站不住，但都可以修。

## 主要修訂（Major）

### M1 核心對比同時改變了四個因素，不能解讀成「隨機切分 vs 時序切分」

- 稿件位置：§6 第一段「Random nested-CV suggests usable ranking signal, but that signal does not translate into reliable future-window decisions」；§9 結論同樣的對比。
- 【確認】兩個協定的差異不只切分方式：

| 項目 | Temporal primary | Nested-CV secondary | 出處 |
| --- | --- | --- | --- |
| 成本函數 | `100*FN + 2*(TP+FP) + 5*FP` | `100*FN + 5*FP`（review 不收費） | `config_temporal.yaml:34-37`、`config.yaml:37-39` |
| review 上限 | 20% | 無 | `config_temporal.yaml:38` |
| 比較對象 | 完全不 review | 固定 logistic 模型 | 兩份 config |
| 搜尋空間 | 8 個候選（logistic、RF） | 56 個候選（另含 XGBoost、SMOTE、全特徵） | `run_metadata.csv` |

- 【確認】nested 的操作點在實務上幾乎不可行：selected procedure 在五個 outer fold 標記為 fail 的比例是 45.5%、64.3%、63.3%、55.9%、42.8%（平均 54.4%）；baseline 是 79.3%、57.3%、67.4%、75.1%、70.9%（平均 70.0%）。由 `formal/outer_test_metrics.csv` 的 TP+FP 除以 outer test 筆數算出。稿件完全沒有報這個數字。
- 為什麼是問題：nested 的 recall 0.84 是靠「把一半以上的晶圓都送去 review」換來的；temporal 被限制最多 review 20%。兩者的 recall、cost 不在同一個決策問題上，把落差歸因於時間外推是不成立的。
- 修改方式：(a) 在 §4 加一張協定差異表；(b) §5.4 報 nested 的 flagged fraction；(c) §6、§9 把因果式的說法改成「兩個協定回答不同問題，不能直接相減」；(d) 用 T6 補一個「同成本、同上限、同候選」的隨機切分對照，才有資格談切分方式的影響。
- 英文範例：*"The two protocols differ in split design, cost function, review cap, comparator, and search space (Table X). The contrast between them is therefore descriptive and cannot be attributed to chronological ordering alone."*
- 狀態：(a)(b)(c) F2 已改；(d) 待 T6（已列入 `docs/exploratory_analysis_plan.md` 的 E3）。

### M2 「時序漂移使校準變差」的歸因過強

- 稿件位置：摘要「indicating worse probability accuracy under temporal shift」；§5.2；§6。
- 【確認】四窗的 Brier skill 分別是 -2.195、+0.012、-0.056、-0.029（`temporal_test_metrics.csv`）。平均 -0.567 幾乎完全來自窗 0。
- 【確認】窗 0 選到的是「class_weight 的 logistic、不校準」。class weighting 會刻意把少數類的分數推高，這種分數本來就不是機率：該窗 test 分數中位數 0.137、第 90 百分位 0.643，而實際 fail 率是 3.5%。
- 勘誤（2026-11-26）：上兩行有三個值進位錯誤。依 CSV，窗 2 的 Brier skill 是 -0.055（-0.05549）、窗 0 test 分數中位數 0.136（0.1363）、第 90 百分位 0.639（0.6394）。稿件已更正；本項結論不變。
- 【確認】選模規則只看成本，不看校準（`experiments/temporal_protocol.py:220-228`）。所以「選到未校準的候選」是程序設計的結果，不需要任何漂移就會發生。
- 【確認】另一個來源是盛行率下降：窗 0 的訓練 fail 率 10.5%，test 只有 3.5%（`window_summary.csv`）。
- 為什麼是問題：稿件把 Brier 變差當成漂移的證據，但資料顯示主因是「程序允許選到非機率分數」。這兩種原因的補救方式完全不同。
- 修改方式：報逐窗 Brier skill；把說法改成「此選模程序產生的分數不能當機率使用」，並把可能原因（未校準候選、盛行率變化、特徵漂移）並列為未分離的因素。
- 英文範例：*"The Brier deficit is concentrated in window 0 (skill -2.20), where the selected candidate was an uncalibrated class-weighted logistic model; skill in the remaining windows ranged from -0.06 to 0.01. Because the selection rule optimises cost and ignores calibration, this result reflects the procedure as a whole and cannot be attributed to temporal shift alone."*
- 狀態：F2 已改。

### M3 Calibrator 的實作與描述不符，而且把分數壓成幾乎常數

- 稿件位置：§4.1「obtains its sigmoid calibrator」；§2.2 引用 Platt 式校準文獻。
- 【確認】實作是對原始分數直接 fit `LogisticRegression(solver="lbfgs")`，使用 scikit-learn 預設的 L2 正則化（C=1.0），不是未正則化的 Platt scaling（`experiments/nested_protocol.py:88-90`）。
- 【確認】效果看得到：唯一選到 sigmoid 的時序窗（窗 1）中，200 筆 test 分數全部落在 0.068 到 0.126 之間；6 個 fail 的分數是 0.079–0.107，和 pass 幾乎分不開。nested 的 selected procedure 平均 calibration slope 是 2.96（fold 0 高達 10.6），slope 遠大於 1 代表分數被過度壓縮。
- 為什麼是問題：讀者會以為用的是標準方法；而且被壓縮的分數會讓 threshold 選擇對極小的分數差異敏感。
- 修改方式：如實描述實作並列為限制；正式結果不可回改；另做未正則化版本的 exploratory 對照。
- 英文範例：*"The calibrator is a logistic regression fitted to the raw base-model score with scikit-learn's default L2 penalty (C = 1.0). It is therefore a regularised variant of sigmoid calibration, and it compresses the calibrated scores (window 1: range 0.068 to 0.126)."*
- 狀態：描述與限制 F2 已改；對照分析待 T6（E2）。

### M4 Primary 檢定幾乎沒有檢定力，稿件應明說

- 稿件位置：§4.6、§5.3。
- 【確認】時序 test 共 35 個 fail、767 列；primary 效果的 95% CI 是 [-118.6, 474.6]，寬度約 593。對照基準成本約 4,563／千片，這個區間相當於 -2.6% 到 +10.4%。
- 【確認】在此成本下，每抓到一個 fail 省 98、每個誤報花 7，所以被 review 的晶圓中至少要有 6.67% 是 fail 才不虧（7/105）。各窗 test 盛行率是 2.4%–9.0%，等於模型的排序必須比隨機好約 1.5 到 2.8 倍才有正效益。
- 為什麼是問題：「沒有證據顯示有效」和「有證據顯示無效」不同；讀者需要知道這個實驗能排除多大的效果。
- 修改方式：在 §4.5 加損益兩平精確度；在 §5.3 用 CI 說明能排除與不能排除的範圍。
- 英文範例：*"Under these coefficients a review policy breaks even only when at least 6.7% of reviewed wafers are fails. The 95% interval excludes cost reductions larger than about 119 units per 1,000 wafers but is compatible with increases up to about 475; it does not establish equivalence."*
- 狀態：F2 已改。

### M5 「分數仍保有排序資訊」說得太滿

- 稿件位置：§5.1「Thus, scores retained some ranking information」；§6 第二段。
- 【確認】逐窗 top-20% lift 是 2.14、0.83、0.56、2.46；窗 1、窗 2 低於 1（比隨機差）。窗 2 的 ROC-AUC 是 0.507，AP 0.092 對該窗盛行率 0.090，等於沒有訊號。平均 1.497 是兩個好窗拉上來的。
- 修改方式：改報逐窗數值，並把結論改成「四窗中有兩窗優於隨機」。
- 英文範例：*"Top-20% lift exceeded 1 in two windows (2.14 and 2.46) and fell below 1 in the other two (0.83 and 0.56); window 2 showed no discrimination (ROC-AUC 0.507)."*
- 狀態：F2 已改。

## 次要修訂（Minor）

| # | 位置 | 問題（均【確認】） | 修改 | 狀態 |
| --- | --- | --- | --- | --- |
| m1 | §5.3 | log loss 的區間被稱為 "percentile CI"；程式是 basic（reverse percentile）bootstrap（`statistical_inference.py:187-192`） | 改稱 basic bootstrap interval | F2 已改 |
| m2 | §4.6 | "configured dependence correction of 0.45"；0.45 是 `1/5 + 0.25` 算出來的（`statistical_inference.py:108-109`） | 改為寫出公式與結果 | F2 已改 |
| m3 | §2.3、§4.6 | 稱 moving-block bootstrap；程式以取餘數繞回（`statistical_inference.py:177`），是 circular 版本 | 如實描述為 circular block resampling；是否補引用待查證，不可憑記憶補 | 描述 F2 已改；引用待 T7 |
| m4 | 摘要、§5.1 | 「平均成本 4,593.1」是四窗平均；「效果 +146.0」是 767 列合併。合併的成本是 4,709.3 對 4,563.2；四窗平均的差是 +119.3 | 兩種算法都寫出並說明 | F2 已改 |
| m5 | §5.1 表 | 沒有逐窗 TP／FP／FN | 補欄位 | F2 已改 |
| m6 | §4.4 | 沒說明 test 使用的是「只用 train 段訓練」的模型，validation 段 200 筆沒有回填訓練 | 補一句並列為限制 | F2 已改 |
| m7 | §3.2 | 沒說明窗 w 的 test 段就是窗 w+1 的 validation 段 | 補一句（這不構成洩漏，但應揭露） | F2 已改 |
| m8 | §5.1 | validation 選擇的不穩定度沒有量化 | 補：32 次「候選×窗」的 threshold 選擇中，13 次選到「全不攔」；各窗 validation 只有 6、7、6、18 個 fail | F2 已改 |
| m9 | §5.2 | pooled calibration 圖最高一箱（平均預測約 0.51、實際約 0.08）主要來自窗 0 的未校準分數 | 在圖說明中點出 | F2 已改 |
| m10 | §5.4 | 「sacrifices recall relative to the low-threshold logistic baseline」沒說 baseline 標記了約 70% 的晶圓 | 併入 M1 的 flagged fraction | F2 已改 |
| m11 | §4.6 | block length 25 的依據沒有交代，也沒有敏感度分析 | 列為限制；敏感度分析放 T6（E4） | 限制 F2 已改；分析待 T6 |

## 超出證據的宣稱

| 稿件說法 | 問題 | 處理 |
| --- | --- | --- |
| "indicating worse probability accuracy under temporal shift"（摘要） | 見 M2，歸因過強 | F2 已改 |
| "that signal does not translate into reliable future-window decisions"（§6） | 見 M1，兩個協定不可直接對比 | F2 已改 |
| "materially change how SECOM results should be interpreted"（§9） | 稿件沒有重現任何前人結果，無法證明「改變了解讀」 | F2 已改為較窄的說法 |
| "scores retained some ranking information"（§5.1） | 見 M5 | F2 已改 |

沒有發現 best／SOTA／production／causal 這類用語被誤用；這部分稿件處理得很乾淨。

## 圖表一致性【確認】

- 表 5.1、5.3、5.4、5.5 的每個數字我都對過 CSV，四捨五入正確。
- `research_v3_temporal_pr_curves.png` 圖例的 AP 與盛行率和 `temporal_test_metrics.csv` 一致。
- `research_v3_temporal_capacity_utility.png`：20% 處平均 utility 為負（我由 `capacity_utility_curve.csv` 算得 -304.4），與正文一致。正文沒提到的是 5% 處平均為 +62.9、10% 處為 +5.0，但窗 2 在這兩處都是負的；F2 已補一句，避免讀者以為低 capacity 是穩定正效益。
- `research_v3_temporal_drift.png` 與 `window_summary.csv` 一致。

## 可重現性缺口

- 兩次正式執行 `git_dirty=true`（稿件已揭露）。處理：T5。
- 稿件沒有交代軟體版本。F2 已在 §8 補上 Python 與主要套件版本（取自 `run_provenance.json` 與 `requirements-research.txt`）。
- 執行時間（temporal 約 2 分鐘、nested 約 2 小時）未報；F2 已補。

## 文獻與引用（我無法連網逐筆查證）

以下是閱讀時注意到、需要在 T7 連網核對的項目，**我沒有驗證任何一筆 DOI 或 arXiv 編號**：

- Zhou et al. (2023) 的作者寫成 "Jieming, P."，姓與名的順序看起來顛倒（其他作者都是「姓, 名縮寫」）。
- Farrag et al. (2024)、Zhai et al. (2024) 是 preprint，稿件已標示；投稿前要確認是否已有正式發表版本。
- Holm (1979) 的 DOI 是 JSTOR 的編號格式，需確認連結有效。
- §2.1 對各篇前人研究的一句話摘要（例如 Farrag 用 random five-fold）需要對原文核對，我沒有讀過這些論文的全文。
- 缺少的文獻類型：concept drift／dataset shift 的方法文獻、時序交叉驗證的方法文獻、PSI 的出處。要補的話必須先查到原始來源，不要憑印象寫。

## 沒有審到的部分

- 我沒有重跑任何實驗，也沒有獨立重算 bootstrap；p 值與 CI 是直接讀 `statistical_inference.csv`。
- 我只核對了稿件引用的數字，沒有逐列稽核 `outer_test_predictions.csv`、`temporal_test_predictions.csv` 的每一筆。
- `tests/test_nested_protocol.py`、`tests/test_temporal_protocol.py` 的測試本體沒有逐行讀，所以「測試確實涵蓋不洩漏」這件事我只確認到測試名稱與 fixture 的層次。
