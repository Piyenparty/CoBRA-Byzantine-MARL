# 重算

使用可信的 Stage8_AuditSelection.zip 與 Stage8_Stratified.zip，解壓到不同目錄。設定 STAGE8_SELECTOR 指向前者根目錄，STAGE8_STRATIFIED 指向後者根目錄，使用 Python 及後者 reference/requirements.txt 版本套件。從本資料夾依序執行 python code/analyze.py calibration、python code/analyze.py assessment、python code/analyze.py expanded。分析從選人實驗的 raw 讀取干預結果。frozen.json 記錄門檻與校準輸入雜湊。metrics 中 seed=0 是每套驗證集內的加總，threshold_mode 為百分比校準目標。PROTOCOL.md 記錄追加驗證判準。verification.txt 保存基準一致性與判準檢查結果。
