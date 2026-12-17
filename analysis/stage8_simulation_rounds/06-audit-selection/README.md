# Stage 8｜固定稽核成本比較選人方式

沿用 Stage8_Stratified.zip 的快照、八集驗證、固定門檻流程及提交 Replay。Checkpoint Bank 基準 797e9ad455eb29df04f97c6f5ba63f12f9f3b8a3。既有驗證和新增四個 Seed 均已用於之前的分析，因此本輪仍屬開發探索。未改正式 Learner 或 Filter。原 frozen Filter 的來源差異仍未解除。

PROTOCOL.md 說明比較。calibration_thresholds.csv 與 frozen.json 為開發校準資料與門檻。metrics.csv 的 seed=0 為每套驗證資料的整組加總。threshold_mode=calibrated 為各方法以相同程序校準，shared 則讓 A、B 共用 A 的門檻。scope=main 計入原始攻擊與無攻擊的正常提交，weak 則只計弱攻擊輪。paired.csv 顯示兩方法相對的告警變化。caught_if_audited 為被選入稽核且被告警的惡意數。

## 重跑

把 STAGE8_STRATIFIED 指向 Stage8_Stratified.zip 的解壓目錄，把 STAGE8_BANK 指向 Checkpoint Bank。採可信來源及相容 CPU PyTorch。從成果目錄執行以下步驟。

    bash code/run.sh calibration
    python code/analyze.py calibration
    bash code/run.sh assessment expanded
    python code/analyze.py assessment
    python code/analyze.py expanded

本輪已保存逐事件結果。重算只需要相容 pandas、NumPy、scikit-learn、Stage8_Stratified 解壓資料，直接執行上述三個 analyze.py 命令即可。整理目錄已有檔案時，run.sh 僅補跑缺檔。資料包保存稽核結果，原始模型仍在前輪私人資料包。
