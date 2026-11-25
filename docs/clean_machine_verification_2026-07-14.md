# Clean-machine 重現驗證紀錄（2026-07-14）

## 驗證範圍與限制

本次遵守「不 stage、不 commit、不 push」限制，因此無法建立一個包含本次
所有未提交修改、同時又是 git-clean 的 commit checkout。實際採用的模擬
方式是：

1. 從目前 `HEAD` 建立一個新的 local clone。
2. 只依 `docs/version_control_inventory_zh.md` 的納管清單，把候選檔案
   overlay 到 clone。
3. 不複製任何既有 smoke/cache/model artifact。
4. 在全新的 CPython 3.9 venv 中，只從 hashed lock 安裝。

因此 smoke provenance 正確記錄基底 git SHA，但 `git_dirty: true` 是預期
結果；它反映 overlay 尚未 commit，不是 provenance 缺陷。真正 clean 的
git state 只能在使用者日後審核並 commit 後驗證。

## 實際環境

- 日期：2026-07-14（Asia/Taipei）
- OS：Windows 10 `10.0.26200`
- CPU：Intel64 Family 6 Model 154 Stepping 3，16 logical CPUs
- Python：3.9.25
- clean venv：`%TEMP%\secom-clean-env-20260714-a`
- simulated checkout：`%TEMP%\secom-clean-checkout-20260714-b`
- 基底 git SHA：`0f5af2c1c66c7349a14a1b2742806b2b7d43d647`

依專案限制，驗證後沒有批量刪除上述暫存目錄。

## 實際命令與結果

### 1. 建立模擬 checkout

> 註（2026-11-26）：以下是 2026-07-14 實際執行的命令紀錄，路徑是專案當時的位置 `D:\AutoML_Semiconductor_Yield_forCodex`（後來搬到 `D:i操作專題\` 底下）。紀錄保持原樣；重做時請把路徑換成目前的專案根目錄。

```powershell
git -c safe.directory='D:/AutoML_Semiconductor_Yield_forCodex/.git' clone --no-hardlinks --no-checkout D:\AutoML_Semiconductor_Yield_forCodex $env:TEMP\secom-clean-checkout-20260714-b
git -C $env:TEMP\secom-clean-checkout-20260714-b checkout --detach HEAD
```

然後以明確清單 overlay research code、configs、tests、dependency files、
raw-data metadata、兩個 raw files 與 compact v2 snapshot。沒有複製本機
smoke 結果。

### 2. 建立 Python 3.9 環境與安裝 hashed lock

```powershell
D:\anaconda3\envs\semiconductor_env\python.exe -m venv $env:TEMP\secom-clean-env-20260714-a
$env:TEMP\secom-clean-env-20260714-a\Scripts\python.exe -m pip install --require-hashes -r requirements-lock.txt
$env:TEMP\secom-clean-env-20260714-a\Scripts\python.exe -m pip check
```

結果：lock 可安裝；`pip check` 回報 `No broken requirements found.`。
Lock 解析出 45 個 hashed project dependencies；run provenance 另完整記錄
47 個實際環境 packages（含 pip 與 setuptools bootstrap tooling）。

安裝期間曾誤啟動第二個相同 pip install；第二個程序因第一個仍持有檔案
而出現 WinError 32，原始 install 隨後正常完成。最終 `pip show`、
`pip list` 與 `pip check` 均成功，沒有把該 transient orchestration error
視為 lock 成功證據。

### 3. Raw data 驗證

```powershell
python scripts/verify_secom_data.py
```

結果：

- `secom_features.txt`：5,389,983 bytes，SHA-256
  `20f0e7ee434f7dcbae0eea9ffff009a2b57f42d6b0dc9a5bd4f00782c0a3374c`
- `secom_labels.txt`：40,638 bytes，SHA-256
  `126884cf453705c9e61a903fe906f0665a3b45ce3639e621edc5c93c89627e03`
- 兩者 variant 均為 `official_crlf`

另從 `https://archive.ics.uci.edu/static/public/179/secom.zip` 實際下載並
交叉驗證，官方 `secom.data` 與 `secom_labels.data` 的 size/hash 完全相同。

### 4. Lint 與 unit tests

```powershell
python -m flake8 experiments --count --statistics
python -m pytest tests -q
```

結果：

- Flake8：0 errors
- Pytest：53 passed，12 warnings，9.93 seconds
- Warnings 為既有 Matplotlib pyparsing deprecations 與一則 scikit-learn
  IsolationForest feature-name warning，沒有 test failure。

### 5. 從 raw data 執行 research smoke run

```powershell
python run_experiment.py --smoke-test --results-dir results/research_v3/clean_smoke_final2
```

結果：

- 2 outer folds 完成
- 1 個精簡 logistic-regression candidate；primary baseline 仍獨立評估
- runtime：54.449 seconds
- resolved config SHA-256：
  `785871f9094619e2bc8da6c7f7efae71ab7eaea8493819c80fcfb769950695d6`
- provenance Python：3.9.25
- provenance packages：47
- provenance raw variants：`official_crlf`, `official_crlf`
- provenance git SHA：`0f5af2c1c66c7349a14a1b2742806b2b7d43d647`
- provenance dirty state：`true`（因未 commit overlay，符合預期）

這是 pipeline/contract smoke test，不是新的正式 scientific result，也不能
取代 v2 snapshot 或 v3 formal evaluation。

### 5b. Research v2 raw-data smoke 與 split config 驗證

```powershell
python run_research_v2.py --smoke-test --results-dir results/research_v2_smoke_clean
python scripts/validate_research_outputs.py --results-dir results/research_v2_smoke_clean --protocol research_v2_repeated_holdout
```

結果：4 個精簡 experiments 全部完成，runtime 11.208 seconds，schema 與
19 個 manifest-covered files 通過驗證。`dataset_splits.csv` 實際記錄：

- configured fractions：train 0.6、validation 0.2、test 0.2
- resulting rows：train 939、validation 314、test 314
- resolved config SHA-256：
  `4c25ce4df3a66ec8d0be2fde867bc09d20ca2b1865c8b058ede5a111ae5bfe69`

這證明 v2 runner 現在實際消耗 config split values，不再使用程式內硬編碼
比例。這仍是 smoke，不會取代既有 v2 formal snapshot。

### 6. Output schema 與 checksum 驗證

```powershell
python scripts/validate_research_outputs.py --results-dir results/research_v3/clean_smoke_final2 --protocol random_stratified_nested_cv_secondary
```

結果：通過。Manifest 覆蓋 10 個輸出檔（manifest 自身依設計不自我
checksum），required files/columns、resolved-config hash、git/raw/package/
runtime provenance 與每個檔案 size/SHA-256 均一致。

## 驗證中發現並修正的問題

第一次 plain clone 讓舊 `.gitattributes` 把 UCI raw CRLF 轉成 LF，造成
byte-level SHA-256 改變。已採取兩層處理：

1. `.gitattributes` 將兩個 raw 檔設為 `-text`，避免新的 Git 正規化。
2. `secom_metadata.yaml` 明列官方 CRLF 與歷史 Git LF-normalized 兩組
   精確 size/hash；validator 只接受這兩組已知 bytes，並將實際 variant
   與 hash 寫入 run provenance。

在未 overlay 官方 raw bytes 的另一個 plain clone 中，LF historical Git
variant 也已單獨驗證通過。日後納管時仍建議明確包含兩個 raw 檔，使新
Git blob 保存官方原始 CRLF bytes。
