# Stage 8 交接附錄

先讀 [研究交接](../RESEARCH_HANDOFF.md) 和 [機器可讀設計紀錄](DESIGN.json)。舊一輪的 [原協定](../08-blind-mixed/PROTOCOL.md)、[鎖定門檻](../08-blind-mixed/LOCK.json) 和 [原報告](../08-blind-mixed/REPORT.md) 對應 2026-12-18 已完成的混合順序驗證。2026-12-19 的主威脅定案適用後續研究與本次明示的事後比較。

| 內容 | 文件與精簡數據 |
| --- | --- |
| 原始 ANA 主問題的現況 | [事後等誤報診斷](ana_primary/README.md) · [數據](ana_primary/metrics.csv) · [重算程式](ana_primary/compare.py) |
| 正常提交的誤報拆解 | [報告](false_positives/REPORT.md) · [逐 Seed 數據](false_positives/metrics.csv) |
| 正常門檻校準 Pilot | [報告](calibration/REPORT.md) · [重現](calibration/README.md) · [逐 Seed 數據](calibration/Stage8_Calibration_Pilot.csv) · [鎖定資訊](calibration/Stage8_Calibration_Pilot_Lock.json) |
| ΔLoss 增量及錯置驗證 | [報告](incremental/REPORT.md) · [重現](incremental/README.md) · [數據](incremental/metrics.csv) · [逐筆配對統計](incremental/paired.csv) · [錯置結果](incremental/placebo.csv) |

重算程式沿用檔案中記載的私人研究包。Git 分支保存報告、程式、設定及精簡指標。完整模型、Replay、原始 JSON 和學姊的論文檔留存於原私人研究檔案。

