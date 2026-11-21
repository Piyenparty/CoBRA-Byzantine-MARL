# CoBRA 共識與 Causal Verification 接入稽核

本文件依 Python／Go 原始碼追蹤資料流。Stage 3 實作只在本機 CPU 的離線 Stag Hunt／QMIX Probe。共識及 Stake 採唯讀稽核，介面契約為研究提案。

## 現有資料流

| 階段 | 介面與資料 | 時序與影響 |
|---|---|---|
| QMIX → Bridge | NQLearner.train 在 Advanced Attack 後，以 sync_with_blockchain(current_episode, q_values_tensor) 傳 [B,T−1,N,A]。Bridge 清理非有限值，在 /dev/shm/shared_sync 為每個 Agent 寫 request_node_i.json，欄位為 episode、agent_id、q_values。單 Agent 的 [B,T−1,A] 攤平。Probe 使用 [2,200,8,6]，每人 2,400 個 Q。 | 正式 Learner 在 episode_num % 100 == 0 進入等待。Probe episode 48 由離線診斷直接呼叫。 |
| Go Verifier → 原始 HDBSCAN | sendUpdateToVerifiers 經 TCP net/rpc 呼叫 VerifyUpdateKRUM（另有 VerifyUpdateRONI）。KRUM 收集達門檻或期限時呼叫 computeScores，getHybridIndices 以 subprocess 執行 our_defense_aggregator.py，傳入 ML NoisedDelta 暫存 JSON。Python 優先掃描 Q-value request，從檔名取得 Agent ID，依 flat length 眾數過濾，再做 HDBSCAN 和未中心化中位數。 | Python 將 accepted_indices、clean_q_values、episode 寫入 qval_filter_response.json。Q 路徑回給 Go ML 驗證的 stdout 是所有 ML 位置索引。Verifier 可簽 Go ML Update 的 commitment，目前沒有獨立 Q evidence 重算 RPC。computeScores 的呼叫可來自 Verifier 收集路徑，log 中的 Miner 標記不足以建立固定角色。 |
| Go → Bridge → QMIX | computeScores 用 client.id 寫 response_node_n.json。Honest.addBlock 也能轉送 Q sideband；缺席時有 ML／GlobalW fallback。Bridge 掃描 n∈[0,N) 並取首個可讀、accepted_indices 非空的回覆。Learner 過濾越界 ID，將向量恢復為 [B,T−1,A]，缺少有效向量時用 accepted Agent 的本地中位數。 | 會阻塞該次訓練。8 Agent 預設上限 200 秒，較多 Agent 按比例增加，逾時全體放行。Bridge 未比對回覆 episode、submission digest 或投票憑證。Python 濾檔未強制同 episode。有效替換可影響 Mixer 及 Online Double-Q 選動作。Go 回傳值為新 Tensor，本地中位數 fallback 可能向參考 Agent 傳遞梯度。 |
| Q_tot 非同步投票 | submit_qtot 在 Online Mixer 輸出 [B,T−1,1] 後寫 qtot_proposal.json，欄位 episode、qtot_values、shape。aggPBFTWatcher 約每 300 ms 檢查，按 episode 去重，直接投同意票。另有 ProposeAggResult 與 CastAggVote RPC。AggVoteMsg 只有 episode、sender_id、agree。 | 門檻為 floor(2N/3)+1，run_bc.sh 預設 N=8 時為六票。達門檻後只把 episode 寫入 qtot_consensus.json。投票未重算 Mixer 或綁定摘要。Learner 不讀回投票結果，寫完提案就計算 loss。 |
| Block／State | createBlock／createBlockSecAgg 生成 BlockData，包含 Iteration、GlobalW、Deltas。Block 另含 StakeMap。RegisterBlock／addBlockToChain 傳播並採納。 | Q sideband／Q_tot 投票檔各自存在，BlockData 沒有 Q 提交或證據欄位。Block.SetHash 涵蓋上一區塊雜湊、時間戳與 BlockData，StakeMap 未納入此雜湊。無法僅靠 block 重播 Causal evidence。 |

episode_num 是 Python 環境 episode 累積計數。run_sequential 每輪增加 batch_size_run，Replay 夠時才呼叫 train。標準 qmix.yaml 的 batch_size_run 為 8，從 0 開始時測得的倍數交集是 0、200、400 等，是否真的進入同步仍取決於該輪有無 train。t_env 計環境步數。Go iterationCount／BlockData.Iteration 屬於 Go ML 流程，Q_tot 投票以 episode 為 key。現行橋接沒有把這些計數器綁成一對一 round mapping。

[Learner 同步](../pymarl2_BC/src/learners/nq_learner.py#L332) · [Bridge](../pymarl2_BC/src/learners/bc_bridge.py#L21) · [Go computeScores](../biscotti/DistSys/krum.go#L60) · [原始 Python 防禦入口](../biscotti/DistSys/our_defense_aggregator.py#L213) · [Verifier RPC](../biscotti/DistSys/krum.go#L286) · [Go 票決](../biscotti/DistSys/main.go#L2500) · [Block](../biscotti/DistSys/block.go)

## Stake 與身份

| ID | 來源 | 實際關係 |
|---|---|---|
| MARL Agent ID | Online Tensor 的 agent 軸、request 檔名和 agent_id | Learner 代各 Agent 寫檔，ID 作為 Q 替換索引。 |
| Go node ID | client.id、peerLookup、peerAddresses | TCP RPC 節點身份，也是 response 尾碼。 |
| Update.SourceID | Go ML Update | 用在 Go ML 更新收集、索引與簽章流程。 |
| Miner／Verifier | Go node ID 的角色集合 | 基於 Stake 票池與區塊雜湊抽選。 |
| Stake Owner | stakeMap 的 Go node ID | settlement 以 Q accepted ID 的整數值直接比對 Go ID。沒有可核驗的 Agent→Node 映射或逐 Agent 簽章。 |

DEFAULT_STAKE=10，STAKE_ENABLED=true，接受加 1，未列入 accepted 減 5，裁剪至 [1,100]。createBlock 與 createBlockSecAgg 呼叫 settleStake。有效且非空的 Q sideband 觸發結算。StakeMap 的 −1 key 儲存最近一次結算 episode；等值時略過。結算遍歷所有 Go node ID。採納外部 block 可更新本地 stakeMap。exportStakesForPyMARL 只輸出當前值。橋接器可把 Stake 帶回 Python，Learner 未將它用作 QMIX 或 TD loss 權重。

getVRFRoles 產生 VRF output/proof，但取票索引由傳入的區塊雜湊 bytes 計算，票池每個節點的票數為 Stake。Stake 可透過角色機率及回覆可用性間接影響防禦。若 Go 節點數大於 MARL Agent 數，額外 node ID 可能缺席 accepted set。身份未綁定時直接用 Agent 1 的 Causal 分數懲罰 Go Node 1，可能懲罰錯誤身份並影響其未來角色機率。

[Stake 規則](../biscotti/DistSys/honest.go#L390) · [初始化與角色選擇](../biscotti/DistSys/main.go#L540) · [抽籤](../biscotti/DistSys/vrf.go#L103)

## 既有 Q_tot Counterfactual

_q_tot_atk、_q_tot_clean、_num_cf 仍存在。同步輪的 no_grad 診斷複製當次提交 Q，將已知 traitor 位置換成 honest mean，對兩張量 gather 同一組 replay actions，再用目前 Mixer 求平均。_num_cf 是兩個平均之差的絕對值，用於界限及 CSV。停用防禦的對應診斷段也存在。這兩段只做 forward，沒有各自的 Optimizer Step、後續回報或接受決策。Stage 3 的 directional contrast 另建立配對訓練路徑。 [Learner 診斷](../pymarl2_BC/src/learners/nq_learner.py#L427)

## Causal Evidence Contract 提案

| 群組 | 欄位與狀態 |
|---|---|
| 身份與提案 | target_agent_id 現有。proposal_id、round_id、submission_id、submitter_node_id 需新增，並與具簽章的身份映射綁定。映射缺席時保留 submitter_node_id 未知。 |
| 快照與資料 | replay_batch_hash、submitted_q_hash 有本地版本。replay_sequence_hash 可依有序 batch hashes 計算。checkpoint_hash、online_model_hash、target_model_hash、optimizer_state_hash 需新增可取回的不可變內容、canonical tensor 編碼與完整計數器／RNG。 |
| 協定與替換 | reference_ids、intervention_mode、K、逐集 seeds、攻擊設定目前可取得。replacement_q_hash、attack_config_hash、evaluation_seed_hash、evaluation_protocol_version、code_version_hash 需明定並綁定實際向量與協定。正式 reference policy 需要獨立驗證。 |
| 結果與決議 | delta_return、uncertainty_summary、hdbscan_decision 與原因已存在 Probe。causal_evidence_hash、proposed_decision、decision_hash 需正式 canonical schema、簽章與決策規則。Stage 3 本地輸出雜湊涵蓋結果和計時，重跑可能因計時改變 hash。 |

Miner 以同一份不可變提交與快照建立配對分支，使用隔離的 Optimizer，提交可重播證據及建議決策。Verifier 按 hash 取資料，核對 Replay、reference、K、逐集 seed 與程式版本，獨立重跑或驗證，使用預先定義的容許誤差比較結果。PBFT 的簽章票應綁定 proposal_id、round_id、evidence_hash、decision_hash；門檻需按實際成員配置確認。Stake 變更需等到具身份綁定的已驗證決議。

Canonical 編碼應指定 shape、dtype、byte order、排序和 NaN 規則。模型版本、不同 BLAS／裝置、浮點誤差、Optimizer state 和 RNG 都可能改變 trajectories。證據位元組完整性及重跑數值容差應分開驗證。

最小正式提案應當要求各 ID 非空、K 為非負整數、雜湊為 SHA-256 並帶編碼版本、決議為固定列舉值。uncertainty_summary 至少需記 n、配對均值、標準誤與區間方法。衍生雜湊須覆蓋有序 Replay 與評估協定，而決議雜湊須覆蓋每個目標的判定和替換內容。相同 proposal_id 出現不同證據時，Verifier 應回報衝突。暫時缺少的身份、Artifact 或重算環境只適用 Shadow 記錄。時間效能可以另存到 telemetry，避免把 wall-clock 秒數混入未來跨節點的 canonical 結果摘要。

## Shadow、Blocking 與成本

最佳候選插入點是正式 Q submission 前擷取同版快照，以及 Mixer/gather 前的替換決策處綁定回覆。Shadow 可將帶版本資料交給獨立資源，保留正式模型、Stake 與決策的現行路徑，事後證據用於稽核或後續輪。Stage 3 僅有本地 evidence 雜湊，未安裝正式 Shadow Hook。

Blocking 需要在更新前等待同一份 submission 的已驗證決議。Bridge 目前具有檔案等待能力。還需要 round／digest 驗證、Verifier 資料存取、簽章、逾時政策及決議回饋。應用短鎖或版本化快照擷取一份一致狀態，讓長時間的 K-step 在副本進行，正式提交前再次檢查版本。現有 Q_tot watcher 發生在 Mixer 輸出後，無法約束已進行的更新。

Stage 3 報告的 clone、更新、rollout、HDBSCAN、序列化與雜湊時間屬本機量測。Miner 同協定運算可用兩分支時間參考。每位 Verifier 若獨立重算，需額外負擔雙分支及資料下載。完整 PBFT 確認、網路傳輸、排隊、簽章與正式吞吐量仍未量測。可研究稀疏觸發或爭議案例優先。只有提交前完成且回饋的結果能影響當次更新。

## 完整訓練比較提案

使用獨立資料鎖定非 Oracle 參考政策與 Causal 決策規則後，用相同初始化、環境、攻擊與節點配置比較 HDBSCAN Only、HDBSCAN + Causal-Assisted Decision，另可加 Shadow 作成本觀測。事前定義回報門檻及持續期，報告 Test Return Mean、t_env、更新次數、達門檻步數、後期平均、跨 seed 變異、依環境終止語意解讀的 Episode Length、FNR／FPR／Malicious Recall／Benign Acceptance、驗證時間、Miner／Verifier 計算成本、共識延遲與總 wall-clock。每份 submission 只計入一次。固定 Replay 的局部 K-step 用於機制診斷，收斂速度需量測完整訓練。
