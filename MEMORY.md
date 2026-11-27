# MEMORY.md

長期專案背景。現況與待辦在 `HANDOFF.md`，規則在 `CLAUDE.md`，這裡不重複。

## 沿革

- 2026-01～02：第一代，Gemini 2.5 Pro 製作，位於 `..\AutoML_Semiconductor_Yield`，已推到 `github.com/Lin060105/semiconductor-yield-app`。PyCaret + Streamlit 展示取向。
- 2026-05～07：第二代，Codex 製作，位於 `..\AutoML_Semiconductor_Yield_forCodex`。先修 demo（05-22 commit `0f5af2c`），再建立 research v2（06-29）與 research v3（07-13～14）。v2、v3 都沒有 commit。
- 2026-11-13：Claude 完成兩代的閱讀與檢查，建立本資料夾與交接文件。尚未開始製作。
- 選題與所有技術判斷都是 AI 做的，沒有老師或課程的書面要求；使用者 Lin 記得的目標是「國科會大專生計畫、碩士論文、期刊的程度」。

## 重要決策與原因

- **研究定位從「高分模型」改成「防洩漏的評估流程」**：第一代的高分來自對整份資料先填補再切分，加上以 accuracy 判斷好壞；在 6.6% fail 的資料上沒有意義。
- **temporal 為 primary、nested CV 為 secondary**：隨機切分會把未來資料混進訓練，時序切分才接近實際使用情境。這個決定是在跑正式結果前寫進 config 的，不能事後對調。
- **成本與 review 上限是情境假設**（escape 100、review 2、overkill 5、上限 20%），不是晶圓廠實際數字。
- **Python 固定 3.9**：PyCaret 3.0 與 scikit-learn 1.2.2 的相容範圍；研究環境沿用以維持同一套 lock。
- **raw 資料檔保留官方 CRLF**：早期 `.gitattributes` 把 `.txt` 轉成 LF，導致 SHA-256 改變；後來對兩個 raw 檔設 `-text`，metadata 同時接受官方 CRLF 與歷史 LF 兩組 hash。
- **Claude 的製作放在獨立的 `_forClaude` 資料夾**（Lin 於 2026-11-13 指定），前兩代資料夾保持唯讀。

- **定位採用「誠實的負面結果 benchmark」**（2026-11-13，Lin 交由 Claude 決定）：現有證據只撐得住這個說法；不換題、不改 primary endpoint。
- **沒有外部繳交對象與期限**（Lin，2026-11-13）：成果是給 Lin 自己內化後再決定是否投稿，所以可讀性與可查證性優先於趕進度。
- **第一代的捏造內容留在 git 歷史即可**（Lin，2026-11-13），不下架、不改寫歷史。
- **Lin 允許 commit 與 push**（2026-11-13）。

## 已知問題的成因

- temporal 結果差：每個 validation 窗只有 6–18 個 fail，threshold 幾乎是在噪音上選的；前 600 筆的 fail 率 10.5%，之後的窗只有 2.4%–9%，盛行率與特徵分布都在漂移。
- 兩次正式執行都是 `git_dirty=true`：Codex 當時被限制不能 commit。
- 文件裡的絕對路徑是 `D:\AutoML_Semiconductor_Yield_forCodex`：資料夾後來被搬進 `D:\ai操作專題\`。
- `run_experiment.py` 與 `config.yaml` 在 v2 時期是 v2 的入口與設定，v3 時被改成 nested CV 專用，v2 另外改名為 `run_research_v2.py` 與 `config_research_v2.yaml`；部分文件沒跟著改。
- 第一代的 `step1.py` 把模型比較數字寫死後畫圖，當時真實的 PyCaret 結果 recall 是 0。
- 2026-11-27 合併進 `main` 後 GitHub CI 第一步就失敗：`ubuntu-latest` 已換成 Ubuntu 26.04，`actions/setup-python` 沒有 3.9 的 build。已把 `.github/workflows/ci.yaml` 固定為 `ubuntu-24.04`（有 3.9.25）。CI 只在 push 到 `main`／`master` 或對它們開 PR 時執行，所以推 `research-v3` 時看不到這個問題。等 GitHub 停用 24.04 時會再壞，因為 Python 3.9 已停止維護，而研究環境規定只用 3.9。
- 線上 demo（`https://semiconductor-yield-app-mw4jsvcuklcgwpcnqmy7gq.streamlit.app`，從 `main` 部署，Streamlit Cloud 用 Python 3.10）在 SHAP 分頁丟出 `TypeError`：`app.py` 對 `st.image` 傳了 `use_container_width`，但 demo 固定用 streamlit 1.31.1，那一版只有 `use_column_width`。舊的 `main` 也是同一行，所以合併前就壞了；2026-11-27 改成 `use_column_width`。README 徽章原本連到另一個打不開的 app 網址，已改成這個。

## 外部資源

- 資料集：UCI SECOM，dataset ID 179，DOI 10.24432/C54305，授權 CC BY 4.0（專案的 MIT 授權不涵蓋資料）。
- 公開 repo：`https://github.com/Lin060105/semiconductor-yield-app`（2026-11-27 起 `main` 是研究版，第一代留在 git 歷史）。
- Python 3.9 來源環境：`D:\anaconda3\envs\semiconductor_env`。

## 更新紀錄

- 2026-11-13：建立本檔。
- 2026-11-17：Fable 5.2 完成第一批文件（模擬審稿、稿件修訂、探索性分析計畫、中文報告初稿）。
- 2026-11-26：Opus 5.5 完成 T1–T6 與 T7 的引用核對（`research-v3` 分支，未 push）；細節見下方 T1–T7 各節與 HANDOFF 第 8.2 節。
- 2026-11-26：第二批（判讀與寫作）由 Opus 5.5 完成，見下方「第二批」一節與 HANDOFF 第 8.3 節。
- 2026-11-26：T7 總驗證完成（兩輪全部通過，HANDOFF 第 8.4 節）。Lin 看過變更摘要後同意，`research-v3` 以新分支 push 到公開 repo（遠端 HEAD `0d2a6e1`）；`main` 仍是第一代內容，要不要合併由 Lin 決定。
- 2026-11-26：push 紀錄 commit `119262e` 也已 push。之後 Lin 把其餘決定全部交給 Claude，見下方「Lin 把決定交給 Claude」一節與 HANDOFF 7.0 最後一項。
- 2026-11-27：Lin 不做外部審查，改由 Claude 自我複核並修正 3 類措辭（同上一節）。
- 2026-11-27：Lin 同意後，`main` 以 fast-forward 合併到 `research-v3`（GitHub 首頁改為研究版；第一代留在歷史）。之後仍在 `research-v3` 工作，公開時再 fast-forward `main`。
- 2026-11-28：收尾檢查發現對外文件落後：`CHANGELOG.md` 仍寫「clean-tag rerun is planned」，也沒記 T4–T7 與 CI／demo 修正；四份 2026-07-14 的舊文件（投稿成熟度、審稿風險、推論稽核、稿件一致性核對）把已完成的乾淨重跑與固定模型對照列成待辦；README 沒寫主要結果，也沒指到稿件與中文報告。已補 CHANGELOG、在四份舊文件開頭加「歷史文件」標示（與 `docs/research_progress_report_zh.md` 相同做法）、README 加 Main Result 與 Where to Read。教訓：完成某項待辦時，要回頭搜尋列出它的舊文件與 CHANGELOG。
- 2026-11-28：Lin 說「我沒有要讀懂，等全部好了我再來讀」，所以 Q6（第二個資料集）改為先查可行性。調查結果在 `docs/second_dataset_feasibility_zh.md`：最有希望的是 Infineon／KAI 的 Zenodo 資料（半導體前段、CC BY 4.0、晶圓層級 good／bad），但晶圓數、bad 數、時間戳是否為絕對時間都要下載後才知道；做／不做的三條規則已在看資料前寫定（其中 bad 晶圓至少 104 片）。
- 2026-11-28：Lin 同意下載後檢查 Infineon／KAI：1,319 片晶圓、264 片 bad（`response.csv` 整份重複了一次，要去重），但 `timestamp` 只有 `timestamp_0`–`timestamp_175`，是製程內的第幾筆，不是日期，資料說明也沒給晶圓順序 → 不符合「能排出時間順序」，依事先規則不做第二資料集。資料只留在暫存資料夾，沒放進專案。不要事後改去試 Seagate、Bosch 備案（等於放寬標準）；除非取得有時間戳的晶圓廠資料，否則 Q6 到此結束。

## 2026-11-17 新增的決策與原因

- **模型分工**：需要統計與方法判斷的工作給 Fable 5.2，步驟明確、可用執行驗證的工作給 Opus 5.5（Lin 要求分類並先做 Fable 的部分）。
- **探索性分析的規格在執行前寫定**（`docs/exploratory_analysis_plan.md`）：設計者已看過全部正式結果，所以這些分析不是盲測；用事前規則限制事後挑選的空間。
- **固定模型的選法**：不依 test 表現挑，而是取設定檔中早已存在的預設（nested 的 primary baseline 與 RF 預設超參數）。
- **不把 temporal 與 nested 的落差歸因於時間順序**：兩個協定同時差了成本、上限、比較對象、候選數；要談時間的影響必須靠「只打亂順序」的對照（E3）。
- **時序 Brier 劣勢的主因是選模規則不看校準**，不是漂移本身；稿件已改寫。
- **正式結果已做過獨立重算**（`scripts/independent_recompute_v3.py`，不共用 `experiments/` 的程式）：數字可信，問題不在計算錯誤。
- **剩餘的防洩漏稽核改用測試而不是人工讀碼**（`docs/independent_audit_zh.md` 的 A1–A5）：起因是發現一個既有測試名稱寫著防洩漏、實際只測了可重現性；光看測試名稱與「53 passed」不能當作沒有洩漏的證據。
- **v2 的最佳模型數字是依 test 表現挑出來的**，只能當歷史紀錄，不能當預期表現。
- **同時間戳的列（14 組、29 列）會讓 block bootstrap 的結果在小數第 5 位不固定**：排序沒有指定次要鍵。修正後的結果寫新目錄，不回改正式結果。

## 2026-11-26 T1（Opus 5.5）

- 副本以「不覆蓋既有檔」方式由 `CODEX` 複製（1,041 檔；跳過 Fable 已放的 6 檔；排除 venv、快取、catboost_info、notebook checkpoint、3 個 logs.log）。兩輪驗證：逐檔 SHA-256、`diff -rq`、兩個 formal manifest（14／10 檔）全部吻合；`CODEX` 沒有任何檔案被改動。
- `.venv` 由 `D:\anaconda3\envs\semiconductor_env`（CPython 3.9.25，Q9 確認存在）建立，hashed lock 安裝成功、`pip check` 無衝突。
- 基準：verify_secom_data 通過、pytest 53 passed、flake8 0、兩個 validator 通過（file_count 14／10，`git_dirty=true`）、temporal smoke（`results/research_v3/claude_smoke_01`，約 90 秒）通過；`independent_recompute_v3.py` 在 3.9 下結果與 Fable 在 3.14 下相同（唯一差異仍是 log loss 上界 1.2e-5）。
- **git status 的兩個非直覺現象**：(1) 被排除的 logs.log、notebook checkpoint、`scripts/catboost_info/` 其實是第一代追蹤的產物，所以在副本顯示為 `D`；(2) 兩個 raw 檔顯示 `M` 只是換行差異（HEAD 存的是舊 `.gitattributes` 轉成的 LF，工作樹是官方 CRLF 且已設 `-text`）；`CODEX` 沒顯示是因為 index 的 stat 快取。T2 會把這兩類變更正式 commit。
- 機器上沒有任何 scheduled push 的 Windows 工作排程。

## 2026-11-26 T2–T4（Opus 5.5）

- **commit 放在 `research-v3` 分支**，`main` 保持與 `origin/main`（第一代公開內容）相同；要不要合併到 main、怎麼 push 由 Lin 在 T7 後決定。
- **結果目錄設 `-text`（`.gitattributes`）**：runner 在 Windows 寫出 CRLF，原本的 `text=auto`／`eol=lf` 規則會在 commit 時改寫位元組，乾淨 clone 後 manifest 的 SHA-256 全部對不上（v2 的 compact manifest 測試也會在 Linux CI 失敗）。這是 T2 才發現的問題，Codex 的 clean-machine 驗證用 overlay 所以沒發現。
- **兩個 v3 formal 目錄整包納管**（約 3 MB），不是只放摘要：validator 需要每個 manifest 檔，獨立重算需要逐列預測。v2 只納管 13 個精簡檔，其餘 v2 大表與根目錄 `results/*.csv|png` 殘留用 `.gitignore` 排除。
- `tests/test_core.py` 拆成「研究必要輸入」與「legacy demo 檔（有 demo 模型時才檢查）」；測試數 53 → 54。
- 乾淨 clone + 全新 `.venv` 跑完 CI 每一步都通過（兩次：T2 後與 T4 後），CI smoke 的 provenance 為 `git_dirty=false`。
- `step1.py` 已從工作樹刪除（Q3）；PyCaret 舊腳本移到 `legacy/`（附 README）。**Streamlit demo（`app.py`、`utils.py`、`output/`、`reports/`）刻意留在根目錄**：搬走會讓 Streamlit Cloud 的入口、Dockerfile 的 `CMD` 與 devcontainer 失效；改用 README 與 Dockerfile 註解標示為 legacy。
- **沒有刪除的重複／殘留檔（批次刪除需 Lin 手動處理）**：根目錄與 `reports/` 的 `secom_processed.csv`（與 `data/` 那份相同，`utils.py` 把它們當備援路徑）、`research_v2_smoke/`、`results/research_v2_smoke/`、`results/` 根層 18 個舊 v2／SHAP 檔、`results/research_v3/` 下的舊 smoke 目錄。後三類已被 `.gitignore` 排除，不影響版本控制。
- v2 最佳組合 10 個 seed 有 5 個選到門檻格點下界 0.05（320 次中 153 次）；已寫入 `docs/independent_audit_zh.md`。

## 2026-11-26 T5–T7（Opus 5.5）

- **provenance 的 `git_dirty` 來自 `git status`（含 untracked）**，所以同一批連續執行時，前一次的輸出目錄會讓下一次被記成 dirty。做法：T5 每跑完一個就先 commit；exploratory 輸出目錄在 `.gitignore` 預設忽略，驗證後用 `git add -f` 納管。
- **clean rerun 的結論**：稿件用到的數字全部重現。殘餘差異來自 RF／梯度提升在 `n_jobs=-1` 下多執行緒加總（約 1e-16），以及由此觸發的 calibration intercept／slope 擬合不穩（BFGS 的 success 旗標會因 1 ULP 擾動翻轉，200 次中 3 次）。這兩個指標只能當描述性、不可逐位重現的數字。
- nested 正式重跑在與其他工作同時執行時花了約 5.5 小時（單獨執行約 2 小時）。
- **同一個行程連續跑多次 temporal runner 會在 Windows 崩潰**（matplotlib Tk 後端，`Tcl_AsyncDelete`，約第 11 次）。批次腳本要先 `matplotlib.use("Agg")`；單次 CLI 執行不受影響。
- **A4 之後 temporal 推論的 log loss CI 上界是 0.152179**（正式檔記錄 0.152167，舊程式同時間列順序未定義）；primary 與 Brier 不變。正式目錄不回改。
- 引用核對：Holm (1979) 稿件原用的 DOI `10.2307/4615733` 在 doi.org 與 Crossref 都查不到；Kapoor & Narayanan 已正式發表於 *Patterns* 2023；Zhou (2023) 第二作者是 Pan, Jieming（ICASSP metadata 把姓名順序弄反）。查證用 Crossref／DataCite／arXiv API 與 OpenAlex；jstor.org 會擋自動查詢。
- Exploratory 結果（E1–E4）只執行與彙整，判讀與寫入稿件留給 Fable 5.2（HANDOFF 第 8.2 節）。

## 2026-11-26 第二批：判讀與寫作（Opus 5.5）

- **分工變更**：Lin 決定第二批改由 Opus 5.5 執行，不額外付費使用 Fable 5.2（「用opus繼續，我沒買MAX的方案」）。因為原本的分工理由是「方法判斷交給 Fable」，所有判斷都攤開寫在 `docs/batch2_method_decisions_zh.md`，讓外部審查（ChatGPT）補上把關。
- **引用來源維持原正式目錄**：`*_clean` 的報告值逐位相同，只當存檔佐證；calibration intercept／slope 因不可逐位重現，稿件不報告。
- **時序選模的兩個結構性質**（讀 `validation_selection.csv` 與程式得出）：(1) 遞增的校準函數不改變排名，而門檻取自驗證分數的唯一值，所以同一個基礎模型的校準版與不校準版決策完全相同；logistic 雙胞胎因此每窗同分，視窗 0、3 是候選 ID 字母順序決定的。(2) 候選的亂數種子含候選編號（`temporal_protocol.py:194`），RF 的校準版與不校準版是不同森林，兩者的差異其實是種子造成的。之後若要改選模規則，要先處理這兩點。
- **E3 的盛行率問題**：打亂順序同時把被評估列的不良率從 4.6% 拉高到 4.8%–7.6%，所以只能說「相符」。用計畫外的「送檢群不良率 ÷ 整體不良率」（打亂 1.50–2.95、時序 0.95）說明差距不只來自盛行率。
- **E4**：主要結論對區塊長度不敏感，但 Brier 次要結論在區塊長度 50、100 時區間包含 0；摘要不放這點（計畫規定 E1–E4 不進摘要），寫在 5.6 與 Limitations。
- **數字稽核腳本** `scripts/audit_report_numbers.py`：稿件、中文報告、口頭指南的數字都由它從 CSV 重算核對。它用「字串是否出現在文件中」比對，並列出沒被涵蓋的小數；改文件數字時要同步更新它。稽核時修正了第一批留下的 3 個進位錯誤；`docs/review_simulated_zh.md` 第 44–45 行仍是舊值（歷史紀錄，未改寫；T7 在下方加了一行勘誤）。
- 參考文獻：Holm（1979）不列期號與連結（OpenAlex 無期號、JSTOR 擋自動查詢）；Zhai 引 arXiv 版，因為會議版作者名單不同且沒讀過。

## 2026-11-26 Lin 把決定交給 Claude

- Lin：「全部都你來決定，我根本不了解這個專題」。Q5–Q9、外部審查流程、合併 `main` 的時機、手動批次刪除的決定與理由都記在 HANDOFF 7.0 最後一項。
- 之後的工作方式：製作面的決定由 Claude 直接做並寫明理由，不把選項清單丟回給 Lin；只把必須由 Lin 本人做的事留給 Lin。
- 2026-11-27：Lin 表示不做 ChatGPT 外部審查。改由 Claude 自我複核（同一個模型，不等於獨立審查），結果在 `docs/batch2_method_decisions_zh.md` 最後一節。之後不要再把外部審查列成 Lin 的待辦。複核抓到的兩個教訓：(1) 比較「重選 vs 固定模型」時要分開講兩個固定模型，固定 RF 的誤報比正式流程多；(2) `ScoreCalibrator` 的 sigmoid 斜率沒有限制為正，「校準不改變排序」只在斜率為正時成立（本研究的每個視窗都是）。
- 「讀懂」不能代勞：Q1 說 Lin 之後可能拿去投稿或寫論文。以 Lin 的名字發表，就要能自己解釋與答辯，也要依學校或期刊的規定揭露 AI 參與。所以之後優先讓 Lin 讀得懂，閱讀起點是 `docs/project_report_zh.md`。
