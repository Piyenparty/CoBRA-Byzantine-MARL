# Stage 8｜模擬結果索引

**初次閱讀請從 [CoBRA Stage 8 研究交接](RESEARCH_HANDOFF.md) 開始。** 交接文件整理原始 ANA 主威脅、已定案方法、關鍵數字與教學順序。後續的事後分析和校準 Pilot 收在 [交接附錄](research_handoff/README.md)。

各資料夾保留已完成模擬的報告與核對用精簡數據。執行始自 Checkpoint Bank 的已封存版本 797e9ad455eb29df04f97c6f5ba63f12f9f3b8a3。資料源、Filter 雜湊差異及經驗性 FPR 界線見各輪報告。完整模型、重跑資料與原始軌跡保存在對應的私人研究包。

|輪次|問題與資料|
|---|---|
|[同一快照重播不同提交](01-replayed-submissions/Stage8_Results.md)|稽核效益選人與原統計模型，以及事後的距離對照|
|[固定候選人](02-fixed-candidates/Stage8_FixedCandidates_Report.md)|距離前兩名共用 Keep／Replace，比較驗證資料及告警|
|[正常提交門檻校準](03-normal-calibration/Stage8_Calibration_Report.md)|校準門檻對新驗證集的遷移|
|[固定組成與新 Seed](04-stratified-validation/Stage8_Stratified_Report.md)|近遠各四集的八集驗證，以及四個新增評估 Seed|
|[保留告警與原始 Q 替換](05-alerts-and-clean-q/Stage8_Alert_And_CleanQ_Report.md)|只允許正 ΔLoss 補警，及對 Seed 92101 的原始 Q 診斷|
|[固定預算的選人比較](06-audit-selection/REPORT.md)|距離前二與效益前二，分開報告原始及弱攻擊|
|[距離第一加效益選人](07-hybrid-audit-selection/REPORT.md)|共用八集驗證，校準 5% 與 7.5%，按預先設定的判準決定是否加跑 Seed|
|[新 Seed 的混合順序驗證](08-blind-mixed/REPORT.md)|凍結候選、門檻與八集驗證，使用六個新 Seed 評估混合順序與消融|

距離排序可以用於稽核候選選擇，相對距離門檻則可以直接用於告警。後四輪重點是固定候選後，驗證有號 ΔLoss 是否改善告警。在原始攻擊、原候選與實測 5% FPR 目標的設定下，四個新增 Seed 的相對距離基準達到 77/80、4.83%。放入稽核效益預估則是候選策略的獨立問題，現有結果尚無法判定其跨 Seed 效益。

後續每輪完成且通過必要檢查後，分別保存報告、結果表、實驗設定及重現資訊。以獨立 commit 記錄結果，原始實驗輸出保持可回溯。
