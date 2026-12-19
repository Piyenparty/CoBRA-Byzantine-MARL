# 重現說明

使用既有 Stage8_AuditSelection.zip、Stage8_HybridSelection.zip 與已展開的 stage8_stratified/reference，再用 reference/requirements.txt 建立相同的 Python 套件環境。將本包解壓至結果目錄，執行 `python /path/to/analyze.py /path/to/workspace`。工作區需包含上述兩個 ZIP 與 stage8_stratified/reference。鎖定 JSON 保存輸入雜湊、門檻與重複試驗的亂數設定。

- metrics.csv 為各驗證集、逐 Seed、逐情境、逐方法的誤報與命中。seed=0 表示在該驗證集內合併 Seed。mode=matched 是固定實測誤報預算的排序比較，development_locked 套用先前用開發資料算出的門檻。cap_per_mille 為每千提交的正常誤報目標，50、75 分別對應 5%、7.5%。
- paired.csv 記錄統計與融合判定的配對變動，按候選是否稽核拆解。
- placebo.csv 記錄交換被選者的 ΔLoss 後的命中分布。swaps_at_least_actual 是 256 次中命中不少於正確配對的次數。

