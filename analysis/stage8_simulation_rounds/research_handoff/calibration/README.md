# 重現說明

使用既有 Stage8_AuditSelection.zip、Stage8_HybridSelection.zip、Stage8_Stratified.zip，分別解壓成工作區底下的 `stage8_selector`、`stage8_hybrid`、`stage8_stratified`，保留三個原始 ZIP。用 `stage8_stratified/reference/requirements.txt` 建立相同的 Python 套件環境。將本包解壓到新的結果目錄，執行 `python /path/to/calibrate.py /path/to/workspace`。程式會確認封存原始資料、重現原始分數及門檻，再產生校準及評估 CSV。

`Stage8_Calibration_Pilot.csv` 的 `seed=0` 為同一驗證集內所有該角色 Seed 的合併。 `cap_per_mille` 的 50 與 75 分別代表 5% 與 7.5%。無攻擊輪 Recall 留空。 `audit_path` 的 1 表示被稽核，0 表示未稽核，all 表示共用。`threshold_subgroups.csv` 記載每套驗證及情境的正常分母與門檻。 `Stage8_Calibration_Pilot_Lock.json` 記載真正套用的各門檻及資料、程式雜湊。

