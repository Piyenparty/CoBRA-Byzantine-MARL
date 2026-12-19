# Stage 8｜委員重驗與提案採納 Pilot

設計基準為 Git commit `c39a62b1735a194f02a8c15204710b4d7b183a47` 的 [CONSENSUS_DESIGN.md](../CONSENSUS_DESIGN.md)。本次在獨立程序真算 QMIX 的 Keep／Replace，並在 Python 模型執行投票與新增區塊紀錄。Go RPC、PBFT 網路訊息、正式區塊寫入與 Stake 結算尚未驗證。

## 原始程式路徑

唯讀核對學姊提供的 `CoBRA-main_原始版.zip`，SHA-256 為 `7a1da035784df26a9a74a8ee7583ebf67305537e0e24b848ae3337a353e94ad4`。

| 路徑 | 已核對的入口與效果 |
| --- | --- |
| Go／Python Bridge | `pymarl2_BC/src/learners/nq_learner.py:311` 呼叫 `bc_bridge.py:21` 的同步方法使用篩選回覆。Learner 第 628 行呼叫 `bc_bridge.py:136` 的 `submit_qtot`。 |
| Q_tot 票決 | `biscotti/DistSys/main.go:2596` 的 `aggPBFTWatcher` 呼叫 `processAggVote`（2541），其完成結果由 `writeQtotConsensus`（2567）寫入 `qtot_consensus.json`。 |
| 區塊採納 | 一條正式接收路徑由 `RegisterBlock`（424）進入 `ProcessVote`（644），達原門檻後送入 `processBlock`（1366）、`addBlockToChain`（1463）。`honest.go:625` 的 `addBlock` 在新增路徑呼叫 `blockchain.go:87` 的 `AddBlockMsg`。 |

兩類票決在該封存版有各自的輸出。後端接入應從正式區塊採納規則著手，並核對部署設定下的其他採納路徑。GitHub 基準缺少完整 Go／Bridge 原始碼。此執行環境的 `/usr/bin/go` 不提供 Go 編譯器命令，沒有可用的本機 Go 工具鏈，因此本次交付以離線票決／採納模型為界。

## 重驗方式

從同一個可信 Checkpoint 的既有 Seed 93401 回放，選封存事件 3、4、7、41 驗證流程。涵蓋兩個無攻擊事件、γ=1.5 原始 ANA、γ=0.5 低強度 ANA。測試案例用來涵蓋正常、修正與誤報，且共用同一訓練 Seed，不能估計母體 FPR、Recall 或共識效能。

每個獨立程序核對固定 Checkpoint、原回放事件與驗證資料，沿用既有 Filter、效益前二、八集驗證、融合分類器及 5% 凍結門檻。兩筆目標各自跑 Keep／Replace 和既有 Repeat Keep 正確性檢查。研究攻擊情境只用於重建已封存的同一提交，沒有作為選人、分數或票決特徵。

本 Pilot 的處置規則是保留原篩選；若所選對象原本放行且融合告警，使用同一份當輪參考中位數修正其輸入。處置清單以每筆有效 Q-value 的 tensor 摘要核對。這只是核對提案中的處置清單，尚未驗證某個實際 Go Block 內的 QMIX 聚合輸出與這些張量一致。投票模型以 8 位成員、原門檻 6 票計算；委員必須重算同一提案的輸入、兩個 loss、ΔLoss、融合分數、告警及處置。票決範例保留每個成員一票，且只對指定提案生效。數值容許差為絕對 1e-9，告警採封存門檻的嚴格大於。

## 驗證結果

- **真實重算**：1 個 Miner 程序及 6 個委員程序各自載入模型和重建 Replay，共 4 個事件、每個事件 2 筆稽核。56 組分數和告警均吻合封存資料，分數最大差約 1.11e-16，委員與 Miner 的 ΔLoss 最大差為 0。封存的逐集 loss 亦一致。
- **離線採納**：4 個合規提案各在第 6 票新增一筆紀錄。少一份核驗只達 5 票時，沒有新增紀錄。重複投票與不同提案的識別沒有湊足門檻。測試中的缺件、輪次不符、ΔLoss 不一致、處置不符、重複目標或超過兩筆，皆未通過。另以實際缺少 Checkpoint／封存回放記錄的程序確認沒有輸出核驗結果。
- **同案例三組對照**：原始 ANA 事件 4 與低強度 ANA 事件 41 的 Agent 0 都在原篩選放行。Miner 稽核與委員重驗兩組都修正 Agent 0，合規版本在模型內採納；委員重驗組拒絕仍使用原提交的同一事件提案。這證明的是處置核對能約束提案，尚未證明優於只由合規 Miner 稽核。無攻擊事件 7 另有兩筆正常提交被修正，需保留為誤報案例，不能宣稱已改善正常提案。
- **成本**：並行 CPU 回放每個委員、每個事件約 3.31–4.60 秒，另有資料準備與程序啟動。六個程序分兩批測試的總批次時間約 53.17 秒。這些時間皆非實際 PBFT／鏈上延遲。

逐案例資料見 [RESULTS.json](RESULTS.json)。

## 重跑入口

以私人研究包 `Stage8_BlindMixed.zip` 與 `Stage8_Checkpoint_Bank.zip` 解壓成 `stage8_blind`、`bank`，並確認與原 [LOCK.json](../08-blind-mixed/LOCK.json) 一致。本次使用 Python 3.12.16、PyTorch 2.7.1+cpu、scikit-learn 1.6.1、NumPy 1.26.4、pandas 2.2.3。只載入可信來源的快照。

```sh
python vote_pilot.py --stage /path/to/stage8_blind --bank /path/to/bank --output /path/to/new-run
```

`vote_pilot.py` 啟動獨立的 `replay_worker.py`，新目錄保存各程序訊息、核驗資料與彙總。網路節點身分、跨硬體數值再現、資料傳輸、逾時重試、Go 實際區塊採納是下一層驗證的項目。
