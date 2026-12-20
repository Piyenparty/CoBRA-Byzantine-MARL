# Stage 8 正式 DistSys 共識接入

本版處理 [原版 DistSys 驗證](../dist_validation/README.md) 找到的缺口。原版 Q_tot 確認只回答 episode，正式區塊的 `GlobalW` 來自另一條更新路徑。此版在正式 Go 執行檔提供明確的 Stage 8 啟動模式，將委員重驗的證據及真正送入共識的 QMIX 輸出放在同一個區塊內。

## 正式資料流

1. 啟動 `DistSys -stage8-config <設定檔>`。此模式有八個固定成員及一名固定提案者。提案者由本機信箱觸發已列在受控 manifest 的回放事件。
2. 提案者使用受信任 Checkpoint 和 Replay，套用既有原始 HDBSCAN、凍結的效益前二選擇、八集驗證、Keep／Replace 與融合門檻。保留原始篩選處置，並依現有 Stage 8 規則修正被稽核、原本放行且融合告警的提交。
3. 回放程式實際把八筆處置後的 Q-value 張量送入該 Checkpoint 的 QMIX Mixer。每筆張量摘要都須等於 Stage 8 的對應處置。把產生的完整 Q_tot 值、shape、checkpoint／replay／驗證資料的摘要、稽核分數及處置寫入區塊的 Stage 8 欄位。
4. 正式 RPC `Peer.RegisterBlock` 檢查提案者、區塊雜湊與前區塊，並在接收節點執行同一輪獨立回放。提案在內容上必須與本機回放完全一致，才能寫入本機持久投票紀錄並簽票。同一輪最多稽核兩個 Agent。
5. 提案者收集原門檻的 6 個不同成員簽票，透過正式 RPC `Peer.CommitBlock` 送交區塊與票證。接收方核對 6 票及本機回放後持久寫入，再呼叫 `Blockchain.AddBlockMsg`。落後節點收到已提交區塊時也走相同檢查。提交後由 `Peer.Stage8Status` 讀取帳本中的完整 Q_tot。

區塊的保留資訊包含上一塊雜湊，因此證據或 Q_tot 發生改變會改變受投票的區塊。成員身分使用 Go 標準 Ed25519 檢查，票證綁定本輪區塊。保存已投票紀錄後才送票，保存帶票證的區塊後再回覆提交。節點重啟先從本機保存的票證重建帳本。原本的 `GlobalW` 仍供舊模式使用，Stage 8 的 Q_tot 有專用欄位。舊模式的角色、訓練、攻擊、Stake 與 Q_tot 確認流程仍由原入口執行。

## 驗收

使用原始 ANA、Seed 93401、封存提交事件 4。Agent 0 和 4 的重驗 ΔLoss 分別為 0.171985912、0.009368662，兩筆均觸發凍結規則的融合告警。本輪八個正式 `DistSys` 程序各自啟動 Python worker，重算相同的處置及 QMIX 輸出。

| 情境 | 觀測 |
| --- | --- |
| 五個成員完成重驗 | 提案者收五票，持續 16 秒後仍沒有節點提交。 |
| 第六個成員缺本機回放資料 | 重驗失敗，該成員沒有簽票，帳本高度 0。 |
| 補齊第六個成員的回放資料 | 六個成員簽票並提交，帳本高度 1。 |
| 兩個成員稍晚加入 | 各自重驗後同步同一個已簽區塊，八份帳本均保存 `[2, 200, 1]` 的 400 個 Q_tot 值。 |
| 全部停止再啟動 | 移除測試回放 manifest 後重開，八份帳本均從本機票證還原同一區塊、同一組 Q_tot。 |

單元測試另核對超過兩筆稽核、缺證據、與本機重算不同的聚合值、五票、重複票。原版創世區塊雜湊及現有回放函式的預設結果均與前輪一致。逐節點觀測見 [RESULTS.json](RESULTS.json)。

## 接入範圍

這是正式 Go 執行入口中的可選研究模式，以既有 Stage 8 Replay worker 驗證真實 QMIX 輸出。本模式綁定本機 loopback，使用固定八成員與固定提案者。現有線上 Learner 每輪自動準備 Checkpoint、Replay 和 manifest、下一輪從區塊取用 Q_tot、完整 PBFT 容錯與長期辨識率均待後續驗證。

## 重現

在有原版 Go 原始碼、相容的 Go／舊 Python Bridge 編譯工具與 Python CPU 回放環境的工作區執行。Runner 建立 Go 複本及測試簽名資料，並啟動真正的 `DistSys` 執行檔。它只上鏈所提供的受控事件，無須原版 MNIST 金鑰。Run 目錄是新的獨立目錄。

```bash
source cobra_toolchain/activate.sh
v/bin/python analysis/stage8_simulation_rounds/native_consensus/run_smoke.py \
  --source cobra_toolchain/source \
  --stage stage8_blind \
  --bank bank \
  --replay-worker analysis/stage8_simulation_rounds/consensus_pilot/replay_worker.py \
  --output /tmp/cobra-stage8-native-smoke
```

`build_overlay.py` 會檢查使用者保有的原始 Go 檔案結構，並只在獨立目錄套用正式入口、區塊資料與帳本新增所需的變更。實測紀錄包括來源摘要，Repo 只保存接入實作、測試程式與精簡觀測。
