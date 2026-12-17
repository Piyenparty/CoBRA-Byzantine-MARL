# Stage 8｜保留告警及原始 Q 診斷

以 Stage8_Stratified.zip 的資料、開發模型與門檻為輸入，模擬使用 Checkpoint Bank 對應版本 797e9ad455eb29df04f97c6f5ba63f12f9f3b8a3。此次沿用研究副本的診斷 Filter。Stage 7 凍結版的來源差異仍待確認。

PROTOCOL.md 說明兩項分析。gate_metrics.csv 中 seed=0 是該驗證集各 Seed 加總。preserve 保留前一輪 5% 相對距離門檻。reserve 先用 4% 相對距離門檻，reserve_base 為其補警前的對照。原始有號 ΔLoss 融合結果為 original_fusion。統計告警及補警皆在開發 Seed 校準。評估既有資料為回溯實驗，沒有獨立於先前設計的新 Seed。

oracle_events.csv 的 median_delta 與 raw_delta 都等於各自的 Keep 損失減 Replace 損失。raw/ 保存兩條替換路徑的逐集損失及該事件在舊實驗的提交、Replay 識別碼。G3 原始 Q 來自目前模擬的注入前資料，僅作診斷。G0 原始 Q Replace 和 Keep 必須精確相同。

## 重算

需 Python 及 Stage8_Stratified.zip 裡 reference/requirements.txt 的套件。將兩個壓縮檔解壓到不同新目錄，令 STAGE8_STRATIFIED 指向上述舊資料的解壓目錄。在本包根目錄執行以下命令。

    python code/gate.py calibration
    python code/gate.py assessment
    python code/summarize_oracle.py

重跑原始 Q 模擬還需要可信的 Checkpoint Bank 解壓路徑與原相容 CPU PyTorch。將 STAGE8_BANK 指向 Checkpoint Bank，從本包以 bash code/oracle.sh 啟動。使用空 raw/ 可重跑全部 20 批，已存在時只補缺檔。無需重新訓練。
