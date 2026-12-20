# CoBRA Stage 8 教學入口

研究程式及結果的固定版本為 `86c9c19e637e283c67b79564dc965890c4262738`。這份導讀適合用一輪八個 Agent 的例子，解釋原版 CoBRA、Stage 8 的因果稽核及共識接入。

## 閱讀順序

| 要學的內容 | 資料 |
| --- | --- |
| 原架構、凍結的選人與告警規則 | [研究交接](RESEARCH_HANDOFF.md) |
| 共識整合設計及驗收條件 | [共識設計](CONSENSUS_DESIGN.md) |
| 原版 DistSys、Q_tot 確認與區塊提交的區別 | [原版 DistSys 實測](dist_validation/README.md) |
| 目前正式可執行的 Stage 8 模式 | [接入報告](native_consensus/README.md)、[投票與重驗](native_consensus/stage8_consensus.go)、[RPC 入口](native_consensus/stage8_service.go) |
| 八節點逐項測試 | [逐節點結果](native_consensus/RESULTS.json) |
| 防禦比較 | [原始 ANA 指標](research_handoff/ana_primary/metrics.csv)、[ΔLoss 增量分析](research_handoff/incremental/REPORT.md)、[凍結盲測報告](08-blind-mixed/REPORT.md) |

## 用一輪八筆提交講解

1. **原架構。** Agent 提交 Q-value。原來的篩選規則以 HDBSCAN 找異常，並以中位數修正。原版的 Q_tot 確認與正式區塊內容各有一條程式路徑。
2. **選兩人。** Stage 8 按預期稽核效益排序，挑前二。入選代表進入稽核。其餘提交沿用統計分數。學習器在評估時掌握的惡意標籤不進入選人與告警。
3. **Keep／Replace。** 對每位候選，從相同 Checkpoint 與 Replay 重做一次學習更新。Keep 保留目標提交，Replace 用排除目標後的合格參考提交之逐元素中位數替換。兩路共用八集驗證。ΔLoss = Keep loss − Replace loss。正值表示替換後的 loss 較低，融合分數還要納入統計特徵才能做告警判定。
4. **形成提案。** 提案者保留原篩選的修正，並對原本放行且因果融合告警的受稽核提交套用替換。以處置後的八筆 Q-value 重算 QMIX。區塊提案包含稽核證據、處置摘要與完整 Q_tot。
5. **委員簽票與提交。** 各節點自行重算，只有證據、處置與 Q_tot 一致才簽票。收齊六個不同成員的票後提交同一區塊。這個位置說明共識層的設計：重驗結果介入區塊的採納條件。

可用原始 ANA、Seed 93401、封存事件 4 說明步驟。Agent 0 與 4 的 ΔLoss 約為 0.172 與 0.00937，皆觸發凍結的融合告警。教學時將告警與真實標籤分開。八節點實測中，五票時帳本維持高度 0。第六票到達後提交，八節點最終保存同一區塊與 400 個 Q_tot 值，全部重啟後也能還原。

## 目前適合怎麼解讀

| 問題 | 已有證據 |
| --- | --- |
| 因果重驗能否影響共識？ | 八節點 `DistSys -stage8-config` 在固定提案者與封存回放下，已驗證重驗能影響投票與實際提交。 |
| 原始 ANA 的辨識誰較強？ | 六個留出 Seed 的事後等誤報比較中，兩套驗證的因果融合各抓 72／120、77／120，相對距離抓 117／120、118／120。此分析使用測試資料對齊誤報預算。 |
| 低強度 ANA 有何觀測？ | 四套歷史驗證在相同 5% 混合 FPR 下，融合比純統計各多辨識 7–12 筆低強度 ANA。 |
| 研究接下來要回答什麼？ | 原始 ANA 為主要威脅。比較 HDBSCAN＋修正、相對距離、同樣效益前二加減 ΔLoss。在開發資料鎖定門檻，用新 Seed 比較 Recall、FPR 與候選覆蓋。線上 Learner 串接與完整 PBFT 容錯也待驗證。 |
