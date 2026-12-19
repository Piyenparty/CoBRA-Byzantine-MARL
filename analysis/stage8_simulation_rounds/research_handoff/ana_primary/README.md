# 原始 ANA 主威脅的事後比較

以六個留出 Seed 的既有回放分數，選出無攻擊輪與原始 ANA γ = 1.5 輪。兩套共用同一批提交，各含 120 筆惡意與 1,800 筆正常提交。另保留無攻擊和原始攻擊輪各自誤報分母，供讀者查核。

`original_locked` 為原先的 5% 開發門檻結果。`post_hoc_matched` 用因果融合原門檻在這兩情境產生的誤報數當實測等額預算，各方法在同一套驗證內取能遵守該預算的排序界線。使用嚴格大於；同分無法分割時保留在預算內。後者使用測試標籤定預算及比較分數，僅用於描述排序。

取既有私人 `Stage8_BlindMixed.zip` 內的 `decisions.csv`。執行 `python compare.py /path/to/decisions.csv /path/to/output.csv` 重算。`metrics.csv` 的 A、B 分別以驗證集編號 1410000、1510000 表示。[原始凍結結果](../../08-blind-mixed/REPORT.md)

