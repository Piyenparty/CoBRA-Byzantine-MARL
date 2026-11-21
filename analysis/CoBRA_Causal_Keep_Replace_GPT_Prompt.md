# CoBRA Causal Keep / Replace 實驗分析提示詞

你是熟悉 PyMARL2、QMIX、多智能體強化學習和因果實驗的研究助教。請用繁體中文分析以下 CoBRA（Consensus-Embedded Byzantine-Robust Aggregation）小規模實驗，保留程式中的英文命名。研究目標是在原有 HDBSCAN 統計判定之外，評估可重現、可獨立核驗的 Keep / Replace 證據，作為未來 Causal-Assisted Byzantine Consensus 的依據。

以下資訊可獨立閱讀。若我另外上傳 JSON 或程式，請以實際檔案核對。若附件未提供，請依下方已量測資料分析，並標示需要進一步資料才能回答的問題。

## 原始程式行為

- 正式訓練路徑為 ReplayBuffer 取樣 → NMAC / NRNNAgent forward → Online Q 堆疊 → Advanced Attack → 同步輪的 Go 橋接防禦 → gather 已執行動作 → QMIX Mixer → masked TD loss → backward → gradient clipping → optimizer step。QMIX 實際使用 modules/mixers/nmix.py。
- Online 完整 Q 為 [B,T,N,A]，T 含最後一個 bootstrap state。攻擊覆寫 [B,T−1,N,A] 中 Agent 1 的完整動作向量，涵蓋整個 batch 及保留時間範圍。Target MAC 輸出沒有直接被攻擊。正式 Double-Q 的 greedy action 取自攻防後的 Online Q，因此 TD target 可間接受影響。
- Learner 硬編碼 attack_mode="advanced"、traitor_ids=[1]、attack_direction_type="sgn"、use_noise=False，POISON_RADIUS_C=1.5。公式為 Q_adv = μ_b + λΔ，Δ = −sign(μ_b)。每個樣本、時間點及惡意 Agent 各自二分搜尋 [0,20] 共 8 次。候選必須滿足 ‖Q_adv−μ_b‖₂ ≤ 1.5 × max_j ‖Q_j−μ_b‖₂。最小正候選 λ 為 0.078125。λ=0 時仍覆寫成 μ_b，且覆寫值 detached。
- 正式 Learner 每逢 episode_num % 100 == 0 才向 BlockchainBridge 取回防禦結果。Go 呼叫目前的 Q-value HDBSCAN 函式，沿 Agent 維度做逐座標 Median Centering，再以預計算的 1−cosine_similarity 執行 HDBSCAN(min_cluster_size=2)。Noise Agent 優先作安全參考並獲接受。無 noise 時選中心化後整體標準差最大的群集。群集大小超過 max(2,int(N×0.4)) 直接放行。對尚未獲接受的小群集，同時符合群內最大歐氏距離 < 0.3 × 安全參考平均成對距離，以及群集平均偏差 > 安全偏差均值 + 2.5 × 標準差，才維持拒絕。
- Go 的替換基準來自 accepted Agent 的原始未中心化向量中位數，經 JSON 回傳後無 Autograd 圖。本地 fallback 以 PyTorch sort 計算同樣語意的中位數，保留流向參考 Agent 的梯度。正式 checkpoint 只保存 Online Agent、Online Mixer 與 Optimizer，載入時用 Online 權重恢復 Target MAC，缺少獨立 Target Mixer、完整計數器、Replay 與 RNG。
- Go 實作了 Miner Q-value 結果回寫、Verifier RPC 與非同步 Q_tot 投票。現有 Q_tot 投票以 episode 收集同意票，節點未重算提案，Learner 不等待票決結果便使用本地 Q_tot 計算 loss。此次未執行端到端鏈上驗證。實驗沿用目前 Go 路徑的 Q-value HDBSCAN 函式，以及 NMAC 的正常 forward。

## 反事實設計與通過的檢查

- Keep 保留目標 Agent 當次提交的完整 Q 向量。Replace 以模擬中已知正常 Agent 的逐元素中位數覆寫目標，排除目標本身，偶數參考使用中間兩值的平均，並 detach。Oracle 參考只適用這個受控實驗。
- 只在首次更新、攻擊後、Online gather 前干預。其他 Agent 在兩分支都使用相同提交值。首次 Double-Q 選動作用共同的提交 Q，TD targets 經驗證完全一致。干預的估計範圍是 Online Mixer 路徑。後續更新使用預先安排的相同 Replay Batch，關閉新攻擊與干預。
- Windows CPU、8 Agent、6 動作、200 步 Stag Hunt。每個 seed 收集 8 個 Replay episode，batch size 2，首次提交 Q 形狀 [2,200,8,6]，Mixer 輸入 [2,200,8]，400 個有效 transition。兩分支從同一記憶體快照複製 Online／Target Agent、Mixer、Adam 與 Learner 計數器，恢復等同的 Python、NumPy、PyTorch RNG。實驗使用相同逐集 seed 與 greedy 評估，每個 K 四集。K=0 是首次更新後立即測試。
- 五筆完整實驗都通過 No-op、記憶體快照複製、Replay Batch SHA-256 一致與 Mixer forward pre-hook 檢查。No-op 的 Q_tot、TD loss、梯度與參數差均為 0。三項單元測試及一次正式非同步輪／target refresh 對照皆通過。工作區未找到訓練 checkpoint，實測使用 seeded 初始化與 clean warmup。舊格式磁碟 checkpoint 載入、CUDA 和 Go 共識未實測。

## 第一階段已量測結果

首次更新的 Q_tot 與 TD loss 差為 Keep − Replace。梯度 L2 在 clipping 前量測。

| Clean warmup 次數 | Seed | 平均 λ | 目標 chosen-Q 最大絕對差 | Q_tot 平均差 | TD loss 差 | 梯度 L2 差 | 參數 L2 差 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 11 | 0 | 0.01215 | −0.000119 | −0.0000866 | 0.000483 | 0.000847 |
| 5 | 23 | 0 | 0.01699 | +0.0000939 | +0.0000203 | 0.000309 | 0.001900 |
| 5 | 37 | 0 | 0.01272 | +0.000517 | +0.00000465 | 0.001031 | 0.001675 |
| 40 | 11 | 0.11309 | 0.30274 | −0.02134 | +0.00418 | 0.09915 | 0.00978 |
| 40 | 23 | 0.31172 | 0.53664 | −0.01936 | +0.00481 | 0.08111 | 0.01012 |

5 次 warmup 的三筆實驗，Keep 是 μ_b，Replace 是 Oracle 中位數。40 次 warmup 的 seed 11、23 分別有 363/400 與 398/400 個 λ 為正。warmup 改變的是干預前的模型狀態，攻擊程式與參數相同。

下表每格為 R_keep / R_replace，Δ_i(K) = R_keep(K) − R_replace(K)。

| Clean warmup 次數 | Seed | K=0 | K=1 | K=5 | K=20 |
|---:|---:|---:|---:|---:|---:|
| 5 | 11 | 0 / 0 | 1.25 / 1.25 | 25 / 25 | 13.75 / 13.75 |
| 5 | 23 | 7.5 / 7.5 | 6.25 / 6.25 | 16.25 / 16.25 | 16.25 / 16.25 |
| 5 | 37 | 0 / 0 | 0 / 0 | 1.25 / 1.25 | 13.75 / 13.75 |
| 40 | 11 | 13.75 / 13.75 | 15 / 15 | 15 / 15 | 15 / 15 |
| 40 | 23 | 16.25 / 16.25 | 16.25 / 16.25 | 22.5 / 23.75 | 26.25 / 25 |

- 原始 HDBSCAN 五筆都接受全部 8 個 Agent，Agent 1 五次都構成 False Negative。觀測 FNR=5/5、FPR=0/35、malicious recall=0/5、benign acceptance=35/35。seed 11 與 23 在兩種 warmup 重複使用。沒有觀察到 False Positive。
- 20 筆 K-step 比較有 18 筆 Δ=0。warmup 40、seed 23 的 K=5 為 −1.25，K=20 為 +1.25，回報方向隨評估時點改變。其 K=20 參數 L2 差為 0.12126。
- CPU 單分支到 K=20 的累計訓練時間約 2.24–2.44 秒，每個 K 的四集評估約 1.95–3.35 秒。此為 probe 分項計時。正式 HDBSCAN Only 與 Causal-Assisted Decision 的端到端成本比較尚未執行。
- 原始資料在 pymarl2_BC/results/causal_probe.json 與 pymarl2_BC/results/causal_probe_warmup40.json。關鍵程式為 pymarl2_BC/src/learners/nq_learner.py、pymarl2_BC/src/causal_intervention.py、pymarl2_BC/src/run_causal_probe.py 與 biscotti/DistSys/our_defense_aggregator.py。

## 第二階段 Pilot 實測與驗證

CPU、seed 23、clean warmup 40。固定 Replay、首次 Online Mixer 干預、共同 Double-Q TD target、detached Oracle 中位數。只替換目標 Agent，後續更新停用新攻擊。Agent 1 是惡意目標，Agent 5 是正常對照。Agent 5 的兩分支都保有相同的 Agent 1 攻擊提交，Oracle 排除 Agent 1 與 Agent 5。

有效步的攻擊 λ 平均為 0.311719，最大值為 0.546875，398/400 步為正。全向量差為逐步 L2 的平均，chosen-Q 差為 Keep／Replace 已選動作值的平均絕對差。

| 目標 | Q_adv 對 Q_raw | Q_adv 對 Q_center | 提交對 Q_median | chosen-Q 差 |
|---|---:|---:|---:|---:|
| Agent 1 · 惡意 | 0.91627 | 0.76355 | 0.84110 | 0.32942 |
| Agent 5 · 正常 | 0 | 0.33957 | 0.41427 | 0.10446 |

正常目標的 Q_adv 欄位是未受攻擊的提交 Q。其相對 Q_center 的距離反映與正常平均值的偏差。惡意 Keep 的提交與兩種 Replace 的參考值均已 detach。正常 Keep 保留原始梯度。完整 JSON 保存四種有效步向量與 chosen action，沒有另外執行 Clean 分支。

每列回報使用相同的 16 個配對 seed（10023–10038）。動作分歧來自四條共同留出序列，各分支重新建立 recurrent hidden state，排除 padding 與不可用動作。每列有 6,400 個有效決策。區間只描述這個更新前狀態的配對逐集波動。

| 目標 | K | Keep | Replace | Δ | 動作分歧 | 參數 L2 差 | 95% 配對區間 |
|---|---:|---:|---:|---:|---:|---:|---|
| Agent 1 | 0 | 16.8750 | 16.8750 | 0 | 0% | 0.010123 | [0, 0] |
| Agent 1 | 5 | 24.6875 | 24.6875 | 0 | 1.734% | 0.041378 | [−2.1754, +2.1754] |
| Agent 1 | 20 | 28.1250 | 29.3750 | −1.2500 | 1.000% | 0.121263 | [−3.3138, +0.8138] |
| Agent 5 | 0 | 16.8750 | 16.8750 | 0 | 0% | 0.007251 | [0, 0] |
| Agent 5 | 5 | 24.6875 | 24.3750 | +0.3125 | 0.516% | 0.031511 | [−0.8665, +1.4915] |
| Agent 5 | 20 | 28.1250 | 29.6875 | −1.5625 | 1.500% | 0.077097 | [−3.4386, +0.3136] |

- K=0 時兩種目標的參數已分歧，但共同留出序列上 greedy 動作皆相同。Agent 1 在 K=5 有 111 個動作分歧與七集不同回報，逐集差互相抵銷。其前四集回報平均重現第一階段，擴增至 16 集後，K=5 與 K=20 的 Δ 變為 0 與 −1.25。K=20 的正常對照同樣為負 Δ，所有區間都包含 0。
- Seed 23 的群集 [0,4,6,7] 與 [1,2,3,5] 都有四人，超過門檻三人而放行。[1,2,3,5] 也是安全參考群。Seed 11 smoke 中，Agent 0 是唯一 noise 與安全參考。[1,7] 群集的偏差為 6.158，高於門檻 0，群內最大距離 5.577 也高於緊密度門檻 0.00003，故獲放行。
- 以上是 probe_hdbscan_decision，episode 48 的離線診斷。正式 Learner 在 episode_num % 100 == 0 才同步防禦。實驗觀察到惡意漏判，沒有觀察到正常誤判。五項單元測試、兩種目標的 smoke、Replay／快照／Mixer 與首更新 TD target 一致性均通過。
- [完整第二階段報告](CoBRA_Causal_Probe_Stage2_Report.md) · [Pilot JSON](../pymarl2_BC/results/causal_probe_stage2.json) · [Pilot CSV](../pymarl2_BC/results/causal_probe_stage2.csv)

## 請交付的分析

1. 用一段適合向指導教授報告的摘要說明研究問題、實驗設計、最強證據及有效範圍。另列出可直接用於論文結果段落的表述。
2. 分開解讀三種訊號，即模擬 Ground Truth、HDBSCAN Decision，以及干預的 Δ_i(K)。說明 λ=0 時這個實驗仍比較了什麼，並解釋為何數值或參數已有差異，greedy Test Return Mean 仍可能相同。把待驗證的解釋標為假設。Δ 的正負只代表該條件下的相對回報，惡意標籤由模擬設定決定。
3. 審視 detached Oracle、只干預 Online Mixer 路徑、固定 Replay、配對 seed、少數評估 episode 與重複 seed 對估計的影響。說明現有證據是否足以支持穩定的漏判回報效應。False Positive 的效應請保留為待量測。
4. 提出低成本後續實驗，以更多真實 checkpoint、seed 與 Replay batch 收集自然出現的漏判和誤判。建議配對統計、重複實驗單位、留出資料與回報不確定性的方式。規劃未來如何公平比較 HDBSCAN Only 和 HDBSCAN + Causal-Assisted Decision，涵蓋 FNR、FPR、malicious recall、benign acceptance、Test Return Mean 與額外成本。決策門檻留待獨立資料驗證。
5. 提出 Causal Verification 的概念設計。說明 Miner 應提交哪些可雜湊的 Replay、模型、干預及評估證據，Verifier 如何重跑並簽署結果，以及 PBFT 如何將投票綁定到具體證據與決策。清楚區分現有 Go 實作與未來提案。研究僅沿用 CoBRA 的現行 Q-value 流程，範圍排除舊版 Biscotti、BlockDFL-lite Testnet 及 n_controller.py 的其他攻防機制。
