# SECOM 原始資料來源與授權

正式研究流程使用本目錄內的 `secom_features.txt` 與
`secom_labels.txt`。兩者分別對應 UCI SECOM dataset 的
`secom.data` 與 `secom_labels.data`；檔名只為了讓用途更清楚而調整，
內容未經前處理。

- 來源：UCI Machine Learning Repository，dataset ID 179
- 頁面：https://archive.ics.uci.edu/dataset/179/secom
- DOI：https://doi.org/10.24432/C54305
- 作者：Michael McCann、Adrian Johnston
- 授權：Creative Commons Attribution 4.0 International（CC BY 4.0）
- 本地下載日：2026-01-28

下載日是依保留下來的原始檔案修改時間重建；UCI 頁面不會記錄本
repository 的實際下載事件。兩個檔案在 2026-02-07 的首次 commit
以前已存在。2026-07-14 另從 metadata 所列 UCI 官方 archive URL 下載
zip 交叉驗證，兩個官方檔案的 byte count 與 SHA-256 均和 repository
內容完全相同。完整來源、日期依據、檔案大小與 SHA-256 位於
`secom_metadata.yaml`。

歷史 Git attributes 曾將 CRLF 正規化為 LF；metadata 因此也明列兩個
LF-normalized Git blob 的 size/hash，驗證器只接受「官方 CRLF」或這個
已知的語意等價 LF 版本，並把實際 variant 與 byte-level hash 寫入每次
run provenance。新的 `.gitattributes` 已禁止再轉換這兩個 raw 檔。

在執行任何研究前請先驗證資料：

```powershell
python scripts/verify_secom_data.py
```

正式設定會在載入資料時再次驗證 SHA-256。專案根目錄的 MIT License
不會取代資料集的 CC BY 4.0 授權；重製或散布資料時仍需保留 UCI 與
原作者歸屬。
