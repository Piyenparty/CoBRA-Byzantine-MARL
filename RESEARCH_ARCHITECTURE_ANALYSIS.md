# CoBRA 原始碼架構與 Causal Research 分析

分析日期：2026-11-19。範圍為此工作目錄可見的研究原始碼、設定、啟動腳本及保存結果；未修改既有程式、安裝套件或啟動訓練。路徑均相對於 repository 根目錄，行號以本次檔案版本為準。本文是靜態程式分析，不是完成端到端實驗的證明。

**證據標記**：**[實作]** 有可追蹤的程式；**[設定]** 選項或替代分支存在，但未證明本次運行使用；**[推測]** 程式依賴可推導的條件效果，尚待運行驗證；**[Unknown]** 缺少足夠證據。下文「目前設定」指 `support/runtime/training-config.txt` 留存的配置快照；它不是所有實驗的真實配置，亦不可取代運行紀錄。

## 1. Executive Summary

CoBRA 將 PyMARL2 風格的合作式 QMIX 訓練，與 Biscotti 風格的 Go 分散式節點和 Python Q-value 異常過濾結合。關鍵是：已追蹤的 MARL 主流程建立**一個 learner、共享的 agent network 和一個 replay buffer**，把同一個 replay batch 的各個 agent Q-value 切片寫成多個檔案；這不是已證實的每個 Go node 各自訓練獨立 MARL 模型的 federated learning。Go 另外保留舊 ML update / block 機制，兩條資料通道不能混為一談。

目前硬編碼把 agent 1 的 learner Q-vector 改成依據其他 agent 的 Q 建構的 bounded sign-direction 數值；每次 learner update 都注入，但只有符合同步條件才執行區塊鏈過濾。若惡意向量進入 `mac_out`，它會影響取出的 Q、QMIX、TD loss 和後續參數；在 double-Q 分支也可能改變 target action。過濾拒絕的向量以 accepted 向量逐元素 median 替代，因而**確實參與學習**。這是依控制流程成立的條件性結論，實際影響大小、是否降低 return，仍需實驗。

Blockchain 的實際作用包括 Go peer 的角色選擇、update/block 傳播，以及觸發外部 Q-filter 和回傳 accepted IDs／median；不能把程式註解中的 PBFT 當成已證明的安全性。Q_tot proposal/投票結果沒有被 learner 讀回。防禦根據 Q 數值幾何而非真實訓練貢獻；無可用對照證據證明任何攻擊已被有效阻擋。可先研究**固定 batch 與模型下，一個 Q 切片的介入對單次 loss、gradient 和更新後 evaluation 的影響**；目前保存機制不足以公平重播完整訓練分支，需先補齊狀態與 round identity。

重要限制：檔案交換可能讀到 stale response；Q 節點 ID 與 Go SourceID 映射並不天然一對一；缺乏已驗證的多節點共識與完整訓練對照。`support/README.md:6-13` 只聲稱短 smoke test，明確指出未達 learner update、未驗證多節點。未找到足以確認完整論文實驗的 checkpoint、成對原始資料與執行紀錄；PDF 圖存在不代表可核驗其來源。檔案閱讀著重可執行研究路徑；環境、第三方依賴快取與二進位檔未逐一反編譯。以下標明 Unknown 的內容不得當作否定所有可能版本的證明。

## 2. Repository 與啟動

```text
CoBRA-main/
├─ pymarl2_BC/  README.md, run.sh, src/{main.py,run,config,envs,runners,controllers,modules,learners,attacks,components}/
│  ├─ results/                  Sacred smoke 等輸出
│  └─ results_plot/             繪圖程式與 final_result PDF
├─ biscotti/                    go.mod, DistSys/*.go, *aggregator.py, ML/Pytorch/
├─ support/                     相容環境、啟動及驗證工具；runtime 含快取與配置快照
├─ PROJECT_ANALYSIS.zh-TW.md    既有分析
└─ .venv/                       本地虛擬環境，非研究原始碼
```

Python 負責環境、網路、訓練、攻擊注入、檔案橋接及 HDBSCAN；Go 負責 peer RPC、角色、驗證、block 與 stake。Shell 負責啟動，YAML 配置，JSON/CSV 交換或記錄；Go 亦嵌入 Python 舊 ML client。名稱與方向見 `pymarl2_BC/README.md` 和 `biscotti/go.mod`。PyMARL2、Biscotti 是可見 framework 來源線索；`nq_learner.py` 攻防區、`bc_bridge.py`、Q-filter sideband 與 stake/Q_tot 程式明顯為研究整合；沒有可信 upstream commit diff，因此具體哪些行由誰新增 **Unknown**。

```mermaid
flowchart LR
 E[stag_hunt 並行環境] -->|obs state reward| R[ParallelRunner]
 R --> B[ReplayBuffer] --> L[NQLearner / 共享 MAC]
 L -->|各 agent 的 batch Q 切片 JSON| F[shared_sync]
 F --> P[Python ML client] --> G[Go peer RPC / verifier / miner]
 G --> H[外部 Python HDBSCAN]
 F --> H
 H -->|accepted IDs + median sideband| G
 G -->|response JSON| L
 L -->|gather + QMIX + TD loss| O[optimizer]
 L -->|Q_tot proposal| G
 G -.投票檔未讀回 learner.-> F
```

`support/README.md:72-83` 提供兩個終端機的現存指令：

```powershell
wsl -d Ubuntu -- bash support/run_nodes.sh
wsl -d Ubuntu -- bash support/run_training.sh
```

這是啟動入口，並非已成功重現證據。原 `biscotti/DistSys/run_bc.sh:1-23` 亦有啟動命令，但包含廣泛 `pkill` 和清空共享目錄，不宜直接執行。`pymarl2_BC/run.sh:14-29,52-64` 是一般批次啟動器，讀 algorithm/env/map 和多次執行；並非已證明適合目前 stag_hunt 的完整命令。Python `src/main.py` 合併 default、env、algorithm 和命令列後分派 `src/run/run.py::run_sequential`，建立 runner、buffer、MAC、learner，再循環收集與訓練。Go 腳本啟動多個 peer；雙方均需相同共享目錄。不同 YAML、baseline attacks、其他 aggregator 和 Sacred 輸出是多個選項／版本，不足以斷言哪一份是學姊最後發表版本；應以實際完整 command、合併配置、commit 和結果配對確認。配置快照 `t_max=1050000`、`buffer_size=1000`、`td_lambda=0.5` 與 `qmix.yaml:11-15,30`、stag YAML:60 不同，顯示存在 override，不能只讀單一 YAML。

## 3. MARL 演算法、環境與訓練

### 3.1 演算法與網路

[實作／設定] `src/config/algs/qmix.yaml:3-30` 指定 epsilon-greedy、`parallel`、`n_mac`、`n_rnn`、`nq_learner`、`mixer=qmix`；`modules/agents/n_rnn_agent.py` 為線性層、GRUCell、輸出線性層；`controllers/n_controller.py` 建立並重用同一 agent module 處理 agent 輸入。`modules/mixers/nmix.py` 將各 agent Q 與 global state 混合；learner 保存 target MAC/mixer (`nq_learner.py:30-83,590-619,682-706`)。因此這條 QMIX 路徑符合 CTDE：集中式 learner/mixer 使用 state，執行時 controller 以局部 obs 和 recurrent hidden state 選動作；需注意 `obs_last_action=True`、`obs_agent_id=False` 是快照而非必然設定。RNN hidden size 64，mixer embedding 32。其他 `vdn.yaml`、`qplex.yaml`、weighted QMIX 等是可選設定，不表示這次已執行，也不代表 MADDPG 或 IQL 被啟用。

### 3.2 環境

`src/envs/__init__.py` 登錄 `stag_hunt`、`one_step_matrix_game` 等；README 的上游環境不能據此視為本地完整可用，`support/README.md:50-57` 特別指出缺的 SC2/Football 資源。快照的 stag hunt 為 20×20、8 個 hunter、8 stag、0 hare，limit 200；共有 right/down/left/up/stay/catch 六動作（`stag_hunt.py:112-121`），availability 依位置與狀態計算（418-445）。局部 observation 為 agent 周圍窗口 `agent_obs=[2,2]`，由 features 與空間大小組成；state 由 grid 或設定的其他表示構成（131-139,351-405,451-465,564-727），確切維度依 feature 設定計算而非固定網路常數。獵物非獨立學習的對抗 agent。agent 在同一格局共同捕獵、共享 scalar environment reward；捕 stag +5、hare +1（此設定 hare=0）、每步及碰撞 0；捕獲條件與凍結由 YAML:7-18 控制。`step`:195-348 在全部獵物消失、所有 agent 凍結或 episode limit 等條件終止；capture_terminal=False。檔頭的舊 reward 描述與實際 YAML 不一致，應以執行設定為準。`one_step_matrix_game.py:27-50` 是 2 agent、joint action 查 payoff、一步終止的另一環境；不是已證明的本次 baseline。

### 3.3 一次訓練

`run/run.py:83-125,174-223`：runner 取得 state/obs/action availability → controller 選 action → environment step 回 reward/termination → episode 寫 buffer → 可抽樣後抽 `batch_size=128` episode，截至有效最大長度 → `learner.train`。scheme 儲存 state、obs、actions、avail_actions、probs、reward、terminated、filled 及 action one-hot；不是存各節點獨立模型。`parallel_runner.py` 與 `action_selectors.py` 分別執行並行環境及 epsilon-greedy。快照 `batch_size_run=8`、buffer 1000、epsilon 1→0.05／100000 env steps、gamma .99、Adam lr .001、TD lambda .5、target interval 200 episodes、test interval 10000 env steps、16 test episodes。每次符合 `buffer.can_sample` 就訓練一次，不是每 100 環境步一次。`episode` 每次加 8，`episode % 100 == 0` 與 8 的交集通常是 200 episode 的倍數；是否首次觸發仍取決於 buffer warm-up。

`NQLearner.train`:84-104 對 batch 每個時間點計算 `[B,T,N,A]` Q；590-619 以 target MAC 和 target mixer、double-Q 選動作並形成 TD-lambda target；623-647 計算 `0.5*(Q_tot-target.detach())²`，以 filled/termination mask 求平均，反向傳播、gradient clipping、optimizer step。649-651 按 episode 更新 target。資料流：

```text
obs, previous action, recurrent hidden → MAC Q[B,T,N,A]
→ attack / 偶爾 filter + replace → gather(replay actions) → mixer(state) → Q_tot
→ TD error 與 target MAC/mixer + reward 的 TD-lambda target 比較
→ masked loss → backward → optimizer → 後續 rollout policy
```

區塊鏈沒有直接更動當次 environment reward 或 replay buffer；它介入抽出的 batch 的 Q，透過後續參數更新間接改變未來 action、trajectory 和 replay。被替換值從 JSON 重建，無從跨 Go/Python 保留 autograd；惡意切片亦使用 `.detach()`，故特定 agent 輸出分支的梯度與正常計算不同，mixer 仍可接受梯度。應以實測 gradient 確認 PyTorch in-place 操作是否在具體版本與路徑下成功。

## 4. Go 節點與 Blockchain

### 4.1 概念與角色

MARL agent 是一個環境決策單位；trainer 是這條 Python 主程序的 learner；Go node 是 peer 進程。Go 內部有 verifier、miner/aggregator、noiser 等角色，`main.go:540-581` 呼叫 `myVRF.getVRFRoles/getVRFNoisers`，依 stake 和 latest block hash 選角色。`support/run_nodes.sh` 和環境皆可設定數量，沒有程式保證 Go node 與 MARL agent 一對一：bridge 以 agent ID 建檔，client 掃固定 0..7；Go update 的 `SourceID` 為 Go client 身份。8 對 8 是設定便利，並非模型架構證明。沒有證據每個 Go node 都獨立收集 MARL trajectory 或訓練 MARL 模型。稱之為 blockchain-assisted centralized MARL / Q-filter 整合較精確；Go 保留舊 distributed ML code，不足以推論完整 MARL FedAvg。

### 4.2 結構、驗證及共識

`biscotti/DistSys/update.go:12-22` 的類 transaction `Update` 有 SourceID、Iteration、Delta、Commitment、Noise、NoisedDelta、Accepted、SignatureList；它是 Go 舊 ML update，**不是** bridge 發出的完整 Q JSON。`blockData.go:10-14` 存 Iteration、GlobalW、Deltas；`block.go:14-27` 存 timestamp、Data、PrevBlockHash、Hash、StakeMap。`SetHash()` 對 previous hash、timestamp、Data 做 SHA-256，程式未將 StakeMap 加入 hash 輸入，不能聲稱 stake 受此 hash 完整綁定。`honest.go:455-489` 把 accepted Delta 加到前一 GlobalW，平均的 Scale 被註解；非一般 FedAvg。`blockchain.go` 管鏈，`main.go:401-473,1335-1476` 負責 RPC 收取、process、加入/傳播；VRF、簽章、commitment、secret share 實作見 `vrf.go`、`kyber.go`。是否所有密碼檢查在本配置被執行及面對惡意 peer 的安全性：**Unknown**。未找到 smart contract 或 EVM 執行證據；此為應用程式內鏈與 RPC，不應推論公鏈或 PoW。

Q-filter 的 `qval_filter_response.json`、原始 Q request、`response_node_*`、`stakes.json`、Q_tot JSON 是 `/dev/shm/shared_sync` 的鏈下檔案，不能直接等同於經鏈共識保存的 transaction。`main.go:2505-2625` 的 Q_tot proposal/vote 有 quorum 寫檔邏輯，watcher 投贊成票；票與 Q_tot 內容綁定、獨立驗證、惡意投票容忍及防重放未獲證明。不能由 `2N/3+1` 或函式名稱直接宣稱完整 PBFT/BFT 保證。`honest.go:625-674` 在接收 block 後優先複製 Q sideband 回 response，fallback 使用 GlobalW；這不證明每一個 Q 檔經共識。

### 4.3 Python ↔ Go 與失敗處理

1. `bc_bridge.py:21-70`：將 `[B,T,N,A]` 每個 agent 的 `[:, :, i, :]` detach、flatten，原子寫 `request_node_i.json`，欄位 `episode, agent_id, q_values`。`client.py` 掃 request（固定 0..7），而 Go `honest.go::computeUpdate` 透過嵌入 Python ML client 取得資料；Go peer 之間使用 `net/rpc`。實際 Q-filter 還直接讀取共享 request 檔，不是單純從 Go Update 還原。
2. `krum.go:60-185` 執行 `our_defense_aggregator.py`；後者讀 request、依長度眾數排除不一致、輸出 `qval_filter_response.json`，包含 accepted agent IDs、逐元素 median 和 episode（`our_defense_aggregator.py:169-255`）。給 Go stdout 的 ML update index 清單在此 Q 分支全部放行，不能將其誤稱對 Go ML gradient 做了相同 Q 防禦。
3. `honest.go:625-674` 讀 sideband 寫 `response_node_i.json`；bridge 讀到第一個非空 accepted 清單即返回，並可讀 `stakes.json`（`bc_bridge.py:80-133`）。`NQLearner.train`:311-378,485 讀名單、reshape median、替換被拒 agent。`submit_qtot`:136 以下另寫 proposal；learner 不等待或讀回 `qtot_consensus.json`。
4. bridge 將 NaN/Inf 清洗；timeout 為至少 200 秒，隨 agent 數增加（21-36,81-88）；超時放行全部，並使用 agent 0 Q 作 fallback，因無拒絕者通常不會進行替換。非空名單在 learner 會過濾越界，空則放行全部；shape 不符採 accepted 本地 median。檔案讀取錯誤重試。**實際程式不檢查 response episode 或長度**（103-107），儘管其他註解聲稱已檢查；可能接受 stale 名單及長度恰好一致的舊 Q。request 逐一寫入且以長度眾數選擇，不能排除同長度不同 episode 混合；固定檔名也有多進程競爭。Go RPC timeout/retry 見 `main.go:29-37,1596-1598`；具體恢復成功與一致性 Unknown。

## 5. Q-value 提交、驗證、聚合與回饋

### 5.1 資料內容與可比較性

[實作] `mac_out_to_defend=mac_out[:, :-1].clone()` 取抽樣 replay 中的每個 batch、時間、agent、全部 action 的 Q，不是 full network parameter、parameter delta、gradient、tabular Q-table，也不是僅實際 action 的 scalar。每個 request 長度 `B × (T-1) × A`；實際 T 是 batch 最大有效時間，含 padding，並非固定 200。若 B=128、T−1=200、A=6，則 153600 個數值／agent；這只是上限示例，不可視每輪固定。所有 agent 的 batch 和時間 index 對齊同一聯合 trajectory，但各自的 observation、hidden state、位置可不同，因此是共同 episode/time/action 語義，**不是對相同 observation/state 的同一函數估值**；將異質 agent vector 距離當惡意程度有混淆。padding/mask 未隨 Q request 傳送，會影響距離。

### 5.2 寫入與讀取證據

`nq_learner.py:109-118,172-253,303-314,355-378,485-516,586-647`：

```python
mac_out_to_defend = mac_out[:, :-1].clone()
attack_mode = "advanced"
traitor_ids = [1]
ENABLE_BLOCKCHAIN_DEFENSE = True
# ... final_poisoned_qvals 依 honest Q 計算 ...
mac_out_to_defend[:, :, t_id, :] = final_poisoned_qvals[:, :, idx, :].detach()
# ... 符合同步條件才呼叫 bridge ...
final_defended_qvals[:, :, bad_idx, :] = replacement_q
mac_out[:, :-1] = final_defended_qvals  # 非同步時則寫 mac_out_to_defend
chosen_action_qvals = th.gather(mac_out[:, :-1], dim=3, index=actions).squeeze(3)
chosen_action_qvals = self.mixer(chosen_action_qvals, batch["state"][:, :-1])
td_error = (chosen_action_qvals - targets.detach())
loss = masked_td_error.sum() / mask.sum()
loss.backward()
```

Q-filter 選 accepted 後 `np.median(flat_qvals[accepted_pos], axis=0)`（`our_defense_aggregator.py:218-241`）；沒有 stake 加權。learner 對**拒絕者替換**，保留 accepted 原值，並非把全部 agent 的 Q 直接平均成一份後送 mixer。若無 BC clean Q，使用 accepted 的本地逐元素 median；即使只有單一 rejected 也在原 tensor 保留其 agent 位置。修改/移除某提交可改變 cluster、accepted 集、median、替換與後續 loss；如果該提交被接受而沒有其他拒絕者，其原值仍進入 mixer。結果也取決於是否真的當輪被讀取及同步成功。

| 變數 | 可由此 Q 路徑影響？ | 說明 |
|---|---|---|
| 當次 action selection / reward / replay | 否，該 batch 已收集 | 後續 optimizer 改變 policy 後可間接影響 |
| 當次 selected Q / Q_tot / TD error / loss | 是，條件性 | gather → mixer → loss |
| TD target | 是，條件性 | `mac_out.clone().detach()` 選 double-Q action；target 數值由 target network/mixer 取得 |
| gradient / model parameters | 是，條件性 | loss backward；被 detach 的輸出路徑不能反向至來源 |
| Q_tot consensus | proposal 可寫 | 沒有證據結果參與本次或下一次 learner 計算 |
| stake | filter 名單可能改變 stake | learner 雖讀取 stakes，未找到其進入 loss/mixer 權重的路徑 |

離線移除節點再聚合在數學上可做，現有 function 接受矩陣；但現有檔案輪替覆蓋，未保證每輪保存所有獨立提交、mask、身份與 RNG，因此不能宣稱現存結果可完整重建。移除改變 median 和群數；應與固定數量的替換 intervention、固定其他權重比較，定義不同 estimand。

## 6. Attack Model

| 攻擊 | 位置與狀態 | 被改變與方式 | 能力及可能影響 | 證據 |
|---|---|---|---|---|
| advanced bounded sign | **[實作且硬編碼]** learner Q | `mu_benign + λ*(-sign(mu_benign))`；8 次二分，λ∈[0,20]，距 honest 中心 L2 不超過最大 honest 距離 ×1.5；detach 覆寫 ID 1 | 模擬攻擊者可讀本 batch 所有 honest Q；偏移 loss，是否 stealth/降 return 未證實 | `nq_learner.py:116-124,172-253` |
| naive magnitude | [設定分支] learner Q | 依 branch 直接放大惡意切片 | 需改程式選 branch；非當前 hardcode | 同檔 125-131 |
| normalized | [設定分支] learner Q | 依 honest Q 與距離限制構造 | 需改 hardcode；不同於真實模型梯度攻擊 | 同檔 132-171 |
| baseline family | [存在但未啟用] learner adapter | signflip、Gaussian、LIE、IPM、minmax、median、trimmed-mean、Krum 分別由 `craft` 處理展平 Q | 具體假設與參數依各檔；不能把名稱當實驗成功 | `src/attacks/baselines/{factory,adapter,*_attack}.py`；learner:282-300 |

[實作] 被選壞人固定 `traitor_ids=[1]`、數量 1、無攻擊起止條件，從 learner 開始訓練後每個 learner update 注入，並不是每個環境 step 修改 action。攻擊者使用其他 agent Q 之 mean、std、最大距離；這是集中式模擬的強知識，不代表真實分散攻擊者可取得。`use_noise=False`；其他 direction 分支未啟用。`attack_mode="none"` 是程式分支，但須留意其他地方對 `honest_ids` 的引用與未初始化風險，不能保證簡單切換即正常。未找到此主路徑直接篡改 environment、rollout action、MARL 模型參數／梯度、Go verifier／aggregator、block consensus 的攻擊注入；Biscotti 舊 ML 程式另有 poisoning 相關分支，不能等同已驗證的 MARL 攻擊。目標是 Q 污染，降低 reward、收斂或破壞合作是待測假設，不是攻擊函式中量測並最佳化的直接目標。`baseline` 命名 signflip 是對 adapter 所傳資料操作，不能聲稱是 model update sign flip。

## 7. Defense 與 Attack–Defense Matrix

| 方法 | 輸入、判斷與門檻 | 操作與時間 | 位置 |
|---|---|---|---|
| Q HDBSCAN + 距離 | 每 agent 全展平 Q；逐維 median 中心化、cosine distance；HDBSCAN `min_cluster_size=2`；noise 優先當 safe，否則選標準差最大的 cluster；`tau_comp=.3*mean_safe_dist`、`tau_dev=mean+2.5*std`；大於 `max(2,int(.4*N))` 的 cluster 放行 | 聚類小群同時 tight 與 deviant 才拒絕；至少保留一者；在 attack 後同步輪次 | `our_defense_aggregator.py:15-118` |
| 逐元素 median replacement | accepted Q 的 median；本地 fallback 同樣 median | 拒絕者被替換而非移除 mixer 的 agent dimension | 同檔 218-228；`nq_learner.py:355-378` |
| bridge 數值與可用性保護 | `nan_to_num`、空清單、超時、shape | 非惡意判定；超時放行全部 | `bc_bridge.py:31-36,81-112`；learner:326-349 |
| 舊 ML RONI/KRUM、簽章／commitment／secret share | 存在於 Go legacy 邏輯；實際啟用路徑依 flags | 路徑依節點角色與模式 | `main.go:217-265,314-355`、`krum.go:60-185,286`、`kyber.go` |
| Q_tot voting | episode、sender、agree 的投票資料 | quorum 寫 consensus file；未見 learner 等待採用 | `main.go:2505-2625` |

防禦不直接評估 contribution 或後續訓練成效；它識別離群幾何並可能誤拒合法 agent。`noise_indices` 被當作 safe、最大變異群被選作參考、單一緊密惡意群及大群放行等設計值得特別測試；與註解「HDBSCAN + Median 交集」不同，median 主要是中心化及替換，不能推論另有獨立 median 檢測交集。同步以外攻擊仍寫入；超時／stale 也可能讓惡意 Q 進 loss。並無經此程式證明的 Byzantine fraction、獨立性與資料分佈條件或安全上界。

| 攻擊 | 對應防禦 | 原理與限制 | 實驗證據狀態 |
|---|---|---|---|
| bounded sign Q | 上述 filter | 數值分群，可被接受或誤判；同步外不過濾 | **Unknown**：未找到可核對完整對照實驗 |
| 大幅 Q | filter + 數值清洗 | 極端值可能易分離；不是保證 | 未證實有效 |
| 多點緊密偏移 | 小群 tight/deviant | 參考集錯誤、大小門檻與噪聲規則可失效 | 未證實有效 |
| stealth／接近 honest Q | 同上 | 差異可能不可分；數值正常仍可負貢獻 | 未證實有效或失效 |
| action / environment / consensus attack | 無已確認對應的主路徑防禦 | 輸入只含 Q，不能推斷保護其他層 | 未找到實驗 |
| model/gradient poisoning | legacy 機制有候選驗證 | 不等於 MARL model update 已保護 | Unknown |

未看到足夠原始資料證明某 defense 已有效或已無效；PDF 存在不能替代 run identity、seed 和對照。

## 8. Stake、Reputation、Incentive

`honest.go:44-54,390-438`：`STAKE_ENABLED=true`，依 Q-filter accepted IDs，每個新 episode 只結算一次，accepted +1、其他 −5，截斷 [1,100]；`main.go:818-881` 給初始 `DEFAULT_STAKE=10`（`main.go:40,818-881`；實際仍依啟動分支）。stake 放入 block 並在 `main.go:1463-1476` 更新；`getRoles`:550-560 把 stake map 送 VRF 角色抽選。`exportStakesForPyMARL`:2627-2648 輸出檔案、bridge 回傳 stakes，但 `nq_learner.py` 沒有將 stakes 用於 mixer 或 Q median，故 **stake → Q aggregation weight / loss 的直接箭頭未確認**。間接路徑 stake → role selection → 是否/何時產生過濾結果 → learner 是有條件的系統假設，尚非實驗因果證據；投票權是否按 stake 加權未找到證據。stake 的 +1/−5 是系統記帳式 incentive/penalty，不是環境捕獵 reward；未見獨立 reputation/trust score 或 token 經濟證據。

ID 映射不一致或 Go node 數超過 agent 數時，未出現在 accepted 清單的 Go ID 也可能受罰；若反覆接受，stake 逐漸集中至上限，先建立信任後攻擊是可能情境而非已實作攻擊。決策依偵測結果，不依直接測量的邊際學習貢獻。缺少安全與公平性的實驗。

## 9. 實驗、結果與可重現性

| 項目 | 可證實狀態 |
|---|---|
| 完整啟動 | `support/README.md:72-83` 兩命令；尚未證明全鏈訓練成功 |
| 無攻擊 baseline | 有 `attack_mode="none"` branch，但硬編碼與 `honest_ids` 作用域需驗證；**沒有已確認可直接執行的無攻擊指令** |
| 攻擊無防禦 | `ENABLE_BLOCKCHAIN_DEFENSE=False` 是硬編碼替代；不是可確定的現有 CLI 對照 |
| 攻擊加防禦 | learner 預設 advanced + True，但需成功跨程序握手及有效 round；僅有啟動命令不等於完成 |
| seeds | 配置快照 `521340963`；`run.sh` 多次啟動與隨機等待，非一份完整固定 seeds 清單 |
| evaluation | `run.py:199-210` 週期性 `test_mode=True`；快照 greedy、16 episodes、10000 env steps；獨立測試 seed 集合未確認 |
| 指標 | runner 記 return、episode length；learner 記 loss、gradient norm、`td_error_abs`、Q/target；程式另有 detection、attack、aggregation diagnostic CSV；命名 `td_error_abs` 實際由已平方 masked loss 統計，勿誤認標準絕對 TD error |
| 保存 | `save_model=False`；若啟用，`save_models` 存 agent、mixer、optimizer，target 恢復不完整；沒有 replay/RNG/environment/Go 檔案完整 checkpoint |
| 實際結果 | `results/sacred/stag_hunt/environment_smoke/1/cout.txt` 等 smoke 記錄；`results_plot/final_result/{attack,ablation,consensus}/*.pdf` 及 plotting scripts 存在；未確認圖的原始成對 run、seed、可追溯資料 |

`support/README.md:12-13` 已說 smoke 無 learner update、無多節點驗證；不能據此說明收斂、攻擊或防禦效能。Malicious acceptance rate 的程式計算參考 `nq_learner.py:380-385`，有程式碼不等於現有可核驗全程結果。收斂速度需事先定義達標 return、固定 horizon 的 AUC 與未達標 censoring，而非僅憑一張曲線。保留環境、實際 config、seed、revision、所有 raw logs 和失敗輪。

## 10. Causal 可行性與架構位置

### 10.1 Agent-level influence

可概念上干預單一 action，觀察下一 state、他人 obs、下一時刻他人 action 與共享 reward；同一時刻其他 agent action 通常已同時選出，不能假設干預後會同步反應。環境 `step` 接受 joint actions，理論上可做 intervention；但未找到完整環境狀態 snapshot/restore API、RNG 與所有 recurrent hidden state 的原子快照。現有 reward 是 team scalar，individual reward 不存在於此 scheme，需另定可觀測 proxy。隨機獵物移動、其他 agents 策略、時間及 hidden state 均須控制；在單軌 rollout 的相關性不是反事實因果效果。

### 10.2 Node-level contribution 與防禦

理想的 A/B：固定同一 network、target、optimizer、buffer/batch、環境、所有 RNG、原始提交和 filter 狀態，A 包含 ID i，B 保持其他輸入固定，分別採刪除及以明確 reference 替代；計算 acceptance、median、Q_tot、loss、gradient，並對相同 evaluation seeds 比較後續 return。以單次 optimizer step 開始可先驗證鏈路，再做短 horizon、多 seed。現有 `save_models/load_models` 只部分 checkpoint，target mixer、buffer/RNG/environment/Go state 未完整恢復；request 與 response 被覆蓋，無可靠完整 round audit，故**尚不能宣稱可公平完整重放**。固定模型與固定 batch 可分離即時影響；長期結果仍受資料分佈改變與隨機性影響。刪除減少 N、改變 HDBSCAN 及 median，與單獨訊息效果混合；固定數量 replacement 是不同且更可比較的 estimand。評估最好保留 held-out seeds，報告 uncertainty 和成本。

現防禦基於向量特徵，通過檢測但降低 held-out 學習表現的更新在概念上可能存在，並未在此資料中證明。Causal intervention 可揭示局部更新對特定時間、batch 和評估分佈的影響，但負貢獻可能來自 honest 非 IID obs、噪聲、運氣或政策探索，**不等於惡意**。跨 checkpoint 和時段驗證，並保留 false positive 成本。

### 10.3 Stake / reward

以 contribution 調整 stake 是未實作的設計；它可能透過角色選擇改變後續驗證，是否提升收斂取決於完整中介鏈與實驗。不能宣稱目前 stake 加權 Q。錯誤懲罰、正回饋集中、策略性操縱基準、額外分支運算均是風險。Reward shaping 可在 environment 或 runner 注入基於 influence 的 intrinsic reward，現有 scheme 的 scalar reward 容許程式修改，但可能改變原本任務最佳策略；這較偏合作 credit assignment，與 Byzantine defense 的直接關係需另立假設和對照。

| 位置 | 可干預 | 可觀察 | 可能研究價值 | 所需修改與限制 |
|---|---|---|---|---|
| Agent Controller | 單 agent action | 其他 agent 下一 action/obs | 協作 influence | 快照 hidden、joint action 與 RNG；非同時因果反應 |
| Environment | action、狀態 | next state、team reward | 精確反事實 | 實作完整 snapshot/restore；獵物隨機性 |
| Reward Mechanism | scalar reward | policy、return | credit assignment | 修改目標與 buffer；非直接驗證防禦 |
| Learner | Q 切片或 target | loss、gradient、短期評估 | 確認學習通路 | 需固定 batch、optimizer、targets；可能切斷 gradient |
| Verifier | acceptance | false acceptance、loss | 貢獻輔助驗證 | 需定義 agent ID 對應、隔離變因；成本高 |
| Aggregator | 提交/替代、accepted 集 | median、Q_tot、更新 | 比較邊際效果 | 重播資料、避免 N/權重混淆 |
| Stake | stake update | 角色抽選、長期 return | 考察激勵 | 需長程多輪；無已確認直接 aggregation weight |
| Offline Audit | 已保存 Q/labels | 反事實 filter 輸出 | 最低入侵 | 目前無完整持久化、不能重播 loss |

### 10.4 因果關係圖：資料依賴與假設

```mermaid
flowchart LR
 S[環境 state / obs] --> A[agent action] --> R[transition / reward]
 R --> B[replay batch] --> Q[agent Q]
 X[硬編碼 attack] --> Q
 Q --> V[Q filter accepted IDs / median]
 V --> D[被拒 Q replacement]
 Q --> D --> M[QMIX Q_tot]
 M --> L[TD loss] --> U[model update] --> A
 V --> K[stake settlement] --> Z[VRF role]
 Z -.有條件且未驗證.-> V
 U -.待實驗.-> P[held-out performance]
```

實線表示可追蹤的程式資料依賴，不代表已估計因果效應；虛線是待驗證的長期假說。可介入 attack、特定 Q、accepted set、stake 或 action；觀察 Q_tot、loss、gradient、角色及 held-out return。混雜／效應修飾包括 checkpoint、policy、batch、agent observation、episode 長度與 padding、環境和網路 RNG、並行次序、stake、異步與 stale response、刪除後 N 的改變。以隨機分派 paired intervention、共同 batch/seed、同等數量控制與多個獨立 seeds 降低混淆，但共同隨機數不保證兩策略行為完全一致。

### 10.5 值得研究的問題

1. **某 Q slice 的實際邊際影響是否與 HDBSCAN 分數一致？** 現有僅數值異常；固定 batch、模型、同數量 reference 做 paired 單步介入，比較 loss/gradient 和 held-out return。需要 raw Q、mask、模型與 optimizer，須增加 audit／重播；效果可能小或高度依 batch。
2. **能否識別通過 filter 但有害的更新？** 現有沒有學習效果檢驗；比較 accepted 更新的 intervention 與對照，估計接受後的短期效應。需固定 evaluation、labels、獨立 seeds；低貢獻不等於攻擊，evaluation noise 可能使結果失敗。
3. **貢獻導向 stake 是否改善長期 robustness？** 目前 +1/−5 依 accepted 與角色選擇；對照固定 stake、現有規則與候選規則，量測集中度、回報及誤罰。需改 stake 與記錄並完成多節點長程實驗，feedback 與成本可能抵銷收益。
4. **agent action influence 是否能改善合作 credit assignment？** team reward 無 individual attribution；固定環境和 hidden state 反事實干預動作，測 next state/reward，再獨立測 shaping。需完整 snapshot 和 reward 擴充；可能改變任務目標且與防禦無直接關係。

## 11. 建議閱讀的關鍵檔案與片段

| 檔案 | 重要度 | 功能與關鍵函式 | Causal 關聯 |
|---|---|---|---|
| `pymarl2_BC/src/learners/nq_learner.py` | 最高 | `train`, `_update_targets`, save/load | 攻防、Q→loss 的介入點 |
| `pymarl2_BC/src/learners/bc_bridge.py` | 最高 | `sync_with_blockchain`, `submit_qtot` | round、stale 和跨程序資料 |
| `biscotti/DistSys/our_defense_aggregator.py` | 最高 | `run_hdbscan_filter`, `main` | selection 與 median 的 intervention |
| `biscotti/DistSys/krum.go` | 最高 | `computeScores`, `getHybridIndices` | Q sideband 如何觸發 |
| `biscotti/DistSys/honest.go` | 最高 | `settleStake`, `createBlock`, `addBlock` | stake 與 response 資料來源 |
| `pymarl2_BC/src/run/run.py` | 高 | `run_sequential`, `evaluate_sequential` | batch、training/evaluation 時序 |
| `pymarl2_BC/src/runners/parallel_runner.py` | 高 | `run` | trajectory、環境 action 與 reward |
| `pymarl2_BC/src/controllers/n_controller.py` | 高 | MAC `forward`, `select_actions` | shared policy、agent influence |
| `pymarl2_BC/src/modules/agents/n_rnn_agent.py` | 高 | agent `forward` | hidden state 與個別 Q |
| `pymarl2_BC/src/modules/mixers/nmix.py` | 高 | mixer `forward` | Q_tot 的集中式 state 依賴 |
| `pymarl2_BC/src/envs/stag_hunt/stag_hunt.py` | 高 | `step`, `get_obs`, `get_state` | 反事實狀態與 reward |
| `biscotti/DistSys/main.go` | 高 | `getRoles`, `processBlock`, Q_tot watcher | node/role/投票與時間 |
| `biscotti/ML/Pytorch/client.py` | 高 | client 檔案讀取 | agent 檔案至 Go 的映射 |
| `biscotti/ML/Pytorch/client_obj.py` | 中 | ML client | legacy update 與維度假設 |
| `biscotti/DistSys/vrf.go` | 中 | VRF role selection | stake 對角色的路徑 |
| `pymarl2_BC/src/components/episode_buffer.py` | 中 | EpisodeBatch/ReplayBuffer | 重播可比性 |
| `pymarl2_BC/src/attacks/baselines/adapter.py` | 中 | baseline attack 介面 | 確定 Q 層級能力 |
| `pymarl2_BC/src/config/{algs/qmix.yaml,envs/stag_hunt.yaml}` | 中 | 演算法和環境配置 | 可重現條件 |
| `support/README.md` | 中 | 現存啟動及限制 | 區分 smoke 與研究結果 |

關鍵片段索引：training loop `run.py:174-196`；action selection `controllers/n_controller.py::select_actions`、`components/action_selectors.py`；Q 計算 `nq_learner.py:98-109`；attack `:172-253`；defense `our_defense_aggregator.py:26-110`；aggregation `:218-228`；stake `honest.go:403-434`；communication `bc_bridge.py:53-69,90-112`；feedback `nq_learner.py:355-378,485-516`；checkpoint `:695-707`；evaluation `run.py:199-210`。上文第 5 節已提供含完整後繼鏈的重要程式片段。

## 12. 尚待確認及第一個小型驗證

最先應做一個**單 batch、單次 learner update 的 paired intervention**：保存同一初始 agent/mixer/target/optimizer、batch 與 RNG，固定其他 Q，以原值、惡意值、固定 reference 替換 agent 1，分別量測 selected Q、Q_tot、TD target、loss、gradient 與單步參數差；另在固定 held-out episodes 評估。此時先隔離 Go 檔案時間問題，再測整合 round；這需要後續得到授權後增設可重播紀錄或測試工具，本階段未實作。量化多 seeds、包含非同步輪及 bridge timeout/stale，是判斷是否值得設計 Causal defense 的前提。

未確認項目：學姊的最終原始 commit 與實驗指令、所有真實 seeds、PDF 對應 raw logs、完整 checkpoint、目前機器上多節點端到端行為、真實跨節點 Byzantine 與理論安全條件、每種 baseline attack 的量化效果、長期貢獻與 stake 對 performance 的因果作用。部分大型環境依賴、Go/Python cache、PDF 圖內數據及二進位檔未逐一解析；未找到證據不代表全世界其他版本不存在。以上推論不應替代實驗或安全證明。

