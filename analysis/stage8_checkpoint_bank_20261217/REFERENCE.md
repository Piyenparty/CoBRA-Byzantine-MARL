# Stage 8 快照使用指南

此資料包為開發研究用。獨立 GitHub 分支 research/stage8-checkpoint-bank-20261217 存放程式、量測表和 SHA256。此私人包額外保存完整權重、6 個訓練緩衝區、逐集損失、必要的離線研究副本與診斷 Filter。沒有使用 Windows 或 WSL 上未推送的檔案。

## 三種用途

1. 比較分數與稽核規則只需 events.csv。安裝 requirements.txt 後，使用 bash reproduce.sh 重算。可用 code/export.py 從 events/ 的逐集數據重新建表。改變損失組合時不要把混合規則調到剛好符合本次測試標籤。
2. 在固定快照重做不同干預或換驗證軌跡，用 private/ 的 .pt。檔名是 Seed 和指定環境步，實際步數及檔案 SHA256 見 manifest.csv。可重做 0 步、50k、100k 或 200k 中實際存在的快照。每個快照保存 learner、target、Adam、亂數狀態及資料格式。訓練用的 Replay 和評估 probe 不相同。後者用固定的 Seed 偏移量再產生，雜湊見 events/。
3. 只有 Seed 139、149、151 的 50k 及 100k 有配對 .buffer，每份含最新 64 集。可抽樣訓練或做短期分支。已測同一狀態抽樣後單步更新的重現性。沒有保存完整環境執行器或驗證與不中斷長訓的逐位元一致性。舊 127、131、137 沒有歷史訓練池，不能用其他 Seed 的 Replay 冒充。

## 重載

使用隔離的 Linux Python 3.12.16 環境，安裝 requirements.txt 及 torch 2.7.1+cpu、pygame 2.6.1、PyYAML 6.0.3、einops 0.8.2 和 matplotlib。從資料夾根目錄執行。完整物件反序列化可執行程式，請先比對 GitHub manifest.csv 的 SHA256，僅載入自己確認來源的檔案。verify 會刷新本地 manifest，建議在副本上執行。

```bash
bash restore.sh verify
bash restore.sh gated 139-50000
bash restore.sh probe 139-100000
```

gated 依預測效益選兩人、執行混合驗證。probe 會稽核八人以便研究多種選法，有較高成本。各自建立新資料夾，已存在時停止。個別快照不得在同一分析中同時當作獨立訓練和測試 Seed。

runtime 是為了重載模型而保留的離線 Python 源碼子集，不能直接視為完整 CoBRA 正式部署。舊版 Stage 7 Filter 凍結雜湊未核實，本包沒有變更正式驗收規則。
