# 定期把本機專案推到 GitHub（自動挑選要新增的檔案）

> **目前停用（2026-11-26 起）。** 研究期間不要執行這支腳本，也不要建立工作排程：它會用 `git add -u` 自動 commit 並 push 到公開 repo，可能把未驗證的變更公開。版本控制改為人工分批 commit，push 只在全部驗證通過後由使用者確認進行。以下內容只留作參考。

本專案提供 `scripts/scheduled_push.ps1`，用來在「本機」定期把變更推到 GitHub。

## 行為規則（很重要）

- 已追蹤（tracked）的檔案：修改/刪除會用 `git add -u` 一律納入。
  - 如果你不想把某個已追蹤檔案的改動推上去：先手動 `git reset -- <file>` 再跑腳本。
- 未追蹤（untracked）的新檔案：只會在「符合 `.autopush.include` 且不符合 `.autopush.exclude`」時自動加入。
  - 這就是「自動判斷是否需要 push」的規則來源：用明確的 allow/deny 規則，而不是猜測內容的重要性。

你可以直接改 `.autopush.include` / `.autopush.exclude` 來符合你團隊的習慣。

## 先決條件

- 你的電腦已安裝 Git，且此 repo 已設定好 remote（例如 `origin`）。
- 你已完成 GitHub 認證（建議 SSH key 或 Credential Manager）。

## 手動測試（建議先 DryRun）

在 repo 根目錄執行：

```powershell
.\scripts\scheduled_push.ps1 -DryRun
```

確認輸出符合預期後再執行：

```powershell
.\scripts\scheduled_push.ps1
```

## 設定 Windows 工作排程器（Task Scheduler）

1. 開啟「工作排程器」→「建立工作」
2. 「一般」：
   - 名稱：`Auto push to GitHub`
   - 勾選「使用最高權限執行」（如果你 Git 認證或 repo 路徑需要）
3. 「觸發程序」：
   - 例如：每天 21:00（台北時間）
4. 「動作」→「新增」：
   - 程式/指令碼：`powershell.exe`
   - 新增引數（建議）：
     - `-NoProfile -ExecutionPolicy Bypass -File "<專案根目錄>\scripts\scheduled_push.ps1"`
   - 起始位置（選填但建議）：`<專案根目錄>`

## 常見調整

- 想允許自動新增某些報告：在 `.autopush.exclude` 先排除 `reports/**`，再把特定檔名加入 `.autopush.include`（例如 `reports/model_comparison.csv`）。
- 想完全不要自動 commit 二進位：維持 `*.pkl`、`*.png` 等在 exclude 即可。

