# Stage 8 共識整合設計

狀態為待驗證。已完成的 Stage 8 是離線稽核，結果見[原研究交接](RESEARCH_HANDOFF.md)。本提案將研究主線移到委員投票前的提案有效性規則。

![共識流程對照](research_handoff/CoBRA_Stage8_Consensus_Comparison.png)

## 提案與投票

1. Miner 沿用 Stage 1，依既有預期效益排序選最多兩筆提交，執行 Keep／Replace。
2. 提案綁定輪次、候選提交、稽核對象、固定的 Checkpoint、Replay、驗證資料與決策版本，附上判定及候選提案實際採取的處置。
3. 驗證委員保留原 Stage 1 重驗，並對同一批對象在各自節點重做兩路 QMIX 更新。共用同一套八集驗證資料，重算 ΔLoss 與融合判定。逐一核對提案的處置是否符合凍結規則。
4. 重驗通過且處置符合規則，委員才對同一份提案投贊成票。沿用 PBFT 門檻、VRF 與 Stake 規則。首版需明訂缺件、逾時及數值容許差的處理方式，再執行對照測試。

模型、Replay 與驗證資料在鏈下提供。雜湊用來核對資料身分，檢查 Miner 的計算需要委員獨立重跑。每輪兩筆限制的是稽核對象，委員各自重驗的成本需另外量測。原始 ANA 為主威脅，低強度 ANA 為敏感度分析。既有離線結果沒有證實原始 ANA 的偵測勝出。

## 最小驗證

先追查原始 Go／Python 版本中，真正決定區塊提交的路徑，區分 Q_tot 旁路票決與已提交區塊。公版 GitHub 缺少部分本機原始檔，應記錄來源、commit 與驗證邊界。[既有共識接入稽核](https://github.com/Piyenparty/CoBRA-Byzantine-MARL/blob/f0d4a0dfcfb6c1957e331426e3a3fc7697084d9f/analysis/CoBRA_Consensus_Causal_Integration_Audit.md)

同一批提交比較原 CoBRA、僅 Miner 使用同一因果判定、委員重驗並約束投票三組。先驗證可重算、提案與資料不一致或缺件時的處理，以及票決結果能否約束實際提交。記錄惡意提案接受率、正常提案誤拒率、驗證與提交延遲、稽核數與重驗總量。若只能測離線回放，明列尚未驗證的區塊提交路徑。
