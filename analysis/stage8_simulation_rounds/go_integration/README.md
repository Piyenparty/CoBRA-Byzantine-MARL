# CoBRA Stage 8 八節點 Go 整合測試

本測試沿用 [Stage 8 共識設計](../CONSENSUS_DESIGN.md) 與 [委員重驗 Pilot](../consensus_pilot/README.md)。設計基準為 `c39a62b1735a194f02a8c15204710b4d7b183a47`，委員重驗程式基準為 `44af3825f5c570c2e220af3c61649f7e452c0d0d`。Go 來源是使用者保留的 `CoBRA-main_原始版.zip`。各 Go 檔案的來源指紋列於 [RESULTS.json](RESULTS.json)。

## 兩條原版路徑

| 路徑 | 原始程式入口 | 本次整合測試 |
| --- | --- | --- |
| Q_tot 票決 | `DistSys/main.go:2596` 的 `aggPBFTWatcher` 讀 Python 產生的 `qtot_proposal.json`，經 `processAggVote` 與 TCP 投票後，由 `writeQtotConsensus` 寫出 `qtot_consensus.json`。 | Python 測試程式寫入一筆固定 Q_tot 提案。八個 Go 程序觀察到聚合投票確認，同時觀測各自的帳本高度。 |
| 區塊提交 | `DistSys/main.go:424` 的 `Peer.RegisterBlock`，經 `Peer.ProcessVote`（644）、`processBlock`（1366）、`addBlockToChain`（1463），呼叫 `honest.go:625` 與 `blockchain.go:87` 的帳本新增方法。 | 八個 Go 程序各以 TCP 收到原版收塊訊息，測試環境排定先本機收塊、再交付其他節點的票。讀取 `client.bc.Blocks` 的高度與最新區塊雜湊，驗證是否確實新增同一區塊。 |

## 因果重驗如何影響投票

用封存 Seed 93401、提交事件 4（原始 ANA）重放。Miner 先用既有 Python worker 產生 evidence。測試的 Go 提案入口限制每個提案兩筆不同的稽核目標，收到提案後各自從本機啟動 Python worker。每個 worker 以原始 Checkpoint、Replay 和同一組八集驗證資料重算 Keep／Replace、ΔLoss、融合分數、告警與處置。同一測試提案後續使用該節點本輪已重算的結果。先測試格式完整但 ΔLoss 不一致的提案，接著提交與重算一致的版本，觀察能否開始投票和提交區塊。

受驗提案使用測試專用 `Pilot.Stage`／`Pilot.Cast`，並將該提案登記在 Go `pendingBlocks`。經核對的票走原版 `ProcessVote` 與同一套帳本新增函式。測試區塊的 `GlobalW` 對應到八筆處置摘要的固定編碼，是專為檢查提案與處置一致性而設的測試值。這組數值沒有用於 QMIX 訓練。

## 實測結果

| 情境 | 八個節點的觀測 |
| --- | --- |
| 原版 Q_tot 正常票決 | 每個節點收到 8 票，確認檔回傳事件 4。區塊票數 0，帳本高度 0。 |
| 原版正常提交，固定交付順序 | 8/8 新增同一區塊，帳本高度 1。 |
| 缺提案證據、提案內容與處置不符 | 所有測試節點拒絕提案，區塊票數 0，帳本高度 0。 |
| 證據中的 ΔLoss 與獨立重算不一致 | 8/8 拒絕採納及隨後的本機投票，區塊票數 0，帳本高度 0。 |
| 一個節點無本機回放資產 | 該節點重驗失敗並拒絕投票，八個節點的觀測均為 0 票、高度 0。 |
| 證據一致，5 票 | 八個節點均觀測到 5 票，帳本高度仍為 0。 |
| 證據一致，第 6 票到達 | 8/8 實際新增同一區塊，帳本高度 1。 |

Miner 與八個節點的 Python worker 使用九個不同的程序。兩個稽核對象為 Agent 0 與 Agent 4，ΔLoss 分別為 0.171986 與 0.009369。九個程序重算的逐集 loss 與封存值的最大絕對誤差為 0。這一輪的 Go 子測試全數通過，共 72.47 秒，包含依序啟動的 CPU 回放批次與 TCP 測試。

## 重跑

使用本機或受控環境的原始 Go 來源與已核對的回放資產。`--go-source` 需要 `DistSys/`、`go.mod`、`go.sum`，以及前一輪編譯準備的 `compatible.mod`、`compatible.sum`。該相容設定用於建置舊的 Go／CPython bridge。回放請以 [RESULTS.json](RESULTS.json) 所列版本為基準，因為封存驗證集的雜湊可能隨 Python／PyTorch 執行環境改變。

```bash
source cobra_toolchain/activate.sh
v/bin/python analysis/stage8_simulation_rounds/go_integration/run.py \
  --go-source cobra_toolchain/source \
  --stage stage8_blind \
  --bank bank \
  --replay-worker analysis/stage8_simulation_rounds/consensus_pilot/replay_worker.py \
  --output /tmp/cobra-stage8-go-new-run
```

原版來源留在原處。Runner 將 Go 來源複製到測試目錄，把 Bridge 檔案路徑指向本輪專用 mailbox，並停用提交成功之後啟動下一輪的 callback。Go 編譯使用 `-vet=off`，原版有既存的 `Printf` 格式診斷。`go-test.log` 及各節點日誌可供本機核對，精簡的觀測值保存於 `RESULTS.json`。

## 論文主張的範圍

本測試檢查八個本機獨立 Go 程序、真實 TCP 收票及原有記憶體帳本的新增操作。測試環境使用固定成員及單輪受控提案。原版常規驗收在正常收票下觀察到提交。原版程式碼仍有獨立的逾時提交分支，完整部署需要使所有採納入口都遵守相同的驗證規則。因果原型測試只啟用測試的驗證入口以及原版投票／提交函式。正式 `DistSys` 預設啟動、VRF 角色抽選、完整 Learner → 聚合 → 區塊共同驗證、重啟後保存、PBFT 換主及容錯保證仍待驗證。此處只有一個既有提交事件，無法由此估計 Recall、FPR 或部署成本。

另一次未固定收塊和收票順序的正常投遞中，八個原版節點都收齊八票，但五秒內只有七個節點提交。第八個節點的日誌顯示其第六票早於本機收塊。後續正常路徑測試固定交付順序，以核對程式入口可到達提交操作。Python 3.8.20／PyTorch 2.4.1 的一次嘗試在回放驗證集雜湊比對即中止，正式紀錄使用可重現封存資料的 Python 3.12.16／PyTorch 2.7.1 CPU 環境。
