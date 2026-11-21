# CoBRA 第二階段 Causal Keep / Replace 實驗報告

## 研究問題

在同一個受控的 Byzantine Q-value Poisoning 環境下，分別對惡意 Agent 1 和正常 Agent 5 執行一次 Keep / Replace，觀察首次學習更新、固定留出序列的動作選擇與 Stag Hunt 回報是否呈現可重現的差異。Ground Truth 來自模擬角色，HDBSCAN Decision 來自離線原始函式，Δ 是 paired Keep − Replace 的回報差。

## 第一階段核對

兩份原始 JSON 均存在，保留原檔。Warmup 5 的三筆 λ_mean 均為 0，首更新參數 L2 差分別為 0.000847、0.001900、0.001675，所有 K 的 Δ 均為 0。Warmup 40 的 seed 11、23 重現下列數值。

| Seed | λ_mean | λ > 0 | 首次 ΔQ_tot | 首次 ΔTD loss | 首次參數 L2 差 | K=0、1、5、20 的 Δ |
|---:|---:|---:|---:|---:|---:|---|
| 11 | 0.113086 | 363/400 | −0.021343 | +0.004181 | 0.009777 | 0、0、0、0 |
| 23 | 0.311719 | 398/400 | −0.019359 | +0.004812 | 0.010123 | 0、0、−1.25、+1.25 |

五筆均通過原有 No-op、Checkpoint Clone、Replay Identity 和 Mixer Input Hook。五輪 HDBSCAN 都接受八個 Agent，Agent 1 的 Ground Truth 為 Malicious。五個更新前狀態共享三個不同 seed，兩組 warmup 重複使用 seed 11 和 23。四個 K 是同一訓練軌跡的不同測點。舊 JSON 只有回報平均，因此缺少逐集配對區間所需的資料。 [Warmup 5 JSON](../pymarl2_BC/results/causal_probe.json) · [Warmup 40 JSON](../pymarl2_BC/results/causal_probe_warmup40.json)

## 程式修改與測量定義

- [nq_learner.py](../pymarl2_BC/src/learners/nq_learner.py) 的 NQLearner.train 在離線首次更新擷取原始 Q、正常 Agent 平均及 λ，沿用原始 Advanced Attack。λ 的平均、最大與正比例只使用有效 transition。原始 Online Tensor 為 [2,201,8,6]，提交 Tensor 為 [2,200,8,6]，實際 Mixer 輸入為 [2,200,8]。首次 Online gather 前只替換目標 Agent，首次 Double-Q TD targets 經逐元素核對完全相同。
- [causal_intervention.py](../pymarl2_BC/src/causal_intervention.py) 的 UpdateProbe.capture_attack 與 intervene 擷取脫離計算圖的診斷副本、計時並套用既有 detached 中位數。Agent 1 的 Keep 是 detached 的 Q_adv。Agent 5 的 Keep 保留原本正常 Q 與梯度，Replace 切斷其被覆寫位置的直接梯度，並阻止額外梯度流向參考。兩者的梯度對照語意有此差別。Oracle 排除 Agent 1 和目標本身，Agent 5 實驗中兩分支的 Agent 1 攻擊提交完全一致。
- [causal_diagnostics.py](../pymarl2_BC/src/causal_diagnostics.py) 的 q_value_diagnostics 保存四種有效步向量 [400,6]、對應 batch／time 索引、chosen actions 和攻擊 λ。全向量主要指標為每個有效步的 L2 再取平均，同時保存整體 Frobenius norm。chosen 差另存帶符號平均與平均絕對值。Agent 5 的 Q_adv 欄位是實際提交的原始 Q，Q_adv − Q_center 只是與正常 Agent 平均的距離。Clean 分支留待後續，因保留 Q_raw 的梯度會改變比較的梯度語意。
- [run_causal_probe.py](../pymarl2_BC/src/run_causal_probe.py) 的 collect_holdout、compare_actions 在訓練 Replay 之外生成四條固定隨機行為序列。兩個 Recurrent Controller 分別從初始 hidden state 沿同一序列重播，包含相同的歷史動作。以 availability 選 greedy action，分母排除 padding、最後 bootstrap state 和無可用動作的決策。chosen_action_q_gap 是兩模型對 Keep 所選同一動作的平均絕對 Q 差。另存每個目標自己的 disagreement，以及可用動作最大 Q 差。留出資料的 seed 與 SHA-256 一併保存。
- evaluate 使用真實 EpisodeRunner 的逐集回報。paired_returns 在相同逐集 seed 上計算差、樣本標準差、配對標準誤和 95% t 區間。區間只描述當前 snapshot、target 與固定評估協定下的逐集波動。全零差會得到 [0,0]，其意義限於抽到的 episode。一集 smoke 的區間為 null。
- [our_defense_aggregator.py](../biscotti/DistSys/our_defense_aggregator.py) 的 run_hdbscan_filter 新增選用 diagnostics，原函式回傳與正式判定分支保留。尺寸直接放行群集的 compactness／deviation 分數僅供紀錄。舊 hdbscan_decision 欄位保留，另用 probe_hdbscan_decision 標示離線決策。正式 Learner 每逢 episode_num % 100 == 0 才同步防禦，第一階段的 episode 13／48 與這次 episode 48 都是 probe 的獨立呼叫。

## 驗證與重跑

兩種目標均通過每對分支的 No-op、Snapshot Clone、Replay Identity、Mixer Input Hook、RNG Restoration、Optimizer State Identity、Target Network Identity 與首次 TD target 一致檢查。五項單元測試通過。另確認一次正式非同步輪的模型、Adam、target refresh 與實驗 Keep 路徑一致，同一提交開關 HDBSCAN diagnostics 的原回傳結果一致。驗證使用 CPU 和記憶體快照。

```powershell
$env:MPLCONFIGDIR = Join-Path (Get-Location) '.causal-venv/matplotlib-cache'
.\.causal-venv\Scripts\python.exe pymarl2_BC/src/test_causal_intervention.py
.\.causal-venv\Scripts\python.exe pymarl2_BC/src/run_causal_probe.py --output pymarl2_BC/results/causal_probe_stage2_smoke.json --seeds 11 23 --warmup 40 --targets 1 5 --k 0 --eval-episodes 1
.\.causal-venv\Scripts\python.exe pymarl2_BC/src/run_causal_probe.py --output pymarl2_BC/results/causal_probe_stage2.json --csv pymarl2_BC/results/causal_probe_stage2.csv --plots pymarl2_BC/results/causal_probe_stage2_figures --seeds 23 --warmup 40 --targets 1 5 --k 0 5 20 --eval-episodes 16
```

## HDBSCAN 診斷

- **Warmup 40、seed 23。** 群集 0 為 [0,4,6,7]，群集 1 為 [1,2,3,5]。兩組大小均為 4，超過門檻 3，均由尺寸規則放行。無 noise，安全參考為群集 1。兩群 compactness 分數約 10.954、15.613，deviation 約 12.977、6.912。兩個門檻分別約 3.324 和 14.840。
- **Warmup 40、seed 11。** Agent 0 是唯一 noise 與安全參考。群集為 [4,6]、[2,3,5]、[1,7]。包含 Agent 1 的群集大小 2，deviation 約 6.158，高於門檻 0，但 compactness 分數約 5.577，高於門檻 0.00003。因未滿足緊密條件，原始規則放行。
- 兩筆提交的 Agent 1 皆是實際漏判，Agent 5 皆是被正確接受的正常對照。無自然出現的正常誤判案例。 [Smoke JSON](../pymarl2_BC/results/causal_probe_stage2_smoke.json)

## Pilot 實測結果

CPU、seed 23、warmup 40，使用固定 Replay 與 detached Oracle。每個 target、K 配對評估 16 集，evaluation seeds 為 10023–10038。留出觀測序列使用 seed 20023–20026。Agent 1 的 λ_mean 為 0.311719，λ_max 為 0.546875，398/400 個有效步為正，比例為 99.5%。Agent 5 的配對沿用同一份攻擊提交。下表全向量統計為平均逐步 L2，chosen-Q 為平均絕對差。

| Target | Oracle IDs | Q_adv 對 Q_raw | Q_adv 對 Q_center | Q_adv 對 Q_median | chosen-Q 的 Keep／Replace 差 |
|---|---|---:|---:|---:|---:|
| 1 · Malicious | 0,2,3,4,5,6,7 | 0.91627 | 0.76355 | 0.84110 | 0.32942 |
| 5 · Benign | 0,2,3,4,6,7 | 0.00000 | 0.33957 | 0.41427 | 0.10446 |

第一階段 λ=0 的案例仍有 Agent 1 的原始網路輸出被 benign mean 覆寫。這次 Agent 1 的 0.91627 量測整體提交改動，0.76355 量測方向性位移，0.84110 量測攻擊提交與 Oracle 中位數的差。這些是不同向量對的距離，不能相加成因果效應。HDBSCAN 仍按正式 Q-value 路徑使用原始攤平輸入。有效時間遮罩套用於本報告的 Q 差與 λ 指標。

| Target | K | Q_tot 差 | TD loss 差 | 梯度 L2 差 | 參數 L2 差 | 動作分歧 | chosen-action Q gap |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | −0.019359 | +0.004812 | 0.081109 | 0.010123 | 0/6400（0%） | 0.002961 |
| 1 | 5 | +0.006267 | +0.005249 | 0.090651 | 0.041378 | 111/6400（1.734%） | 0.002759 |
| 1 | 20 | −0.005682 | −0.000171 | 0.044914 | 0.121263 | 64/6400（1.000%） | 0.003575 |
| 5 | 0 | −0.004135 | −0.001146 | 0.038866 | 0.007251 | 0/6400（0%） | 0.001217 |
| 5 | 5 | +0.000998 | +0.000404 | 0.013573 | 0.031511 | 33/6400（0.516%） | 0.002638 |
| 5 | 20 | −0.001769 | +0.0000127 | 0.006532 | 0.077097 | 96/6400（1.500%） | 0.002634 |

Q_tot、loss 和梯度來自該 K 對應的最後一次更新，參數差在該次更新後取值。動作分歧使用所有 Agent 的有效決策。兩個目標在 K=0 已有 Q 與參數差，但固定留出序列上的 greedy 動作全相同。K=20 時正常目標的整體動作分歧較高，惡意目標的參數 L2 差較大，顯示這兩項指標在此 Pilot 的排序會不同。

| Target | K | R_keep | R_replace | Δ | 配對標準差 | 配對標準誤 | 95% 條件式區間 |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 0 | 16.8750 | 16.8750 | 0 | 0 | 0 | [0, 0] |
| 1 | 5 | 24.6875 | 24.6875 | 0 | 4.0825 | 1.0206 | [−2.1754, +2.1754] |
| 1 | 20 | 28.1250 | 29.3750 | −1.2500 | 3.8730 | 0.9682 | [−3.3138, +0.8138] |
| 5 | 0 | 16.8750 | 16.8750 | 0 | 0 | 0 | [0, 0] |
| 5 | 5 | 24.6875 | 24.3750 | +0.3125 | 2.2127 | 0.5532 | [−0.8665, +1.4915] |
| 5 | 20 | 28.1250 | 29.6875 | −1.5625 | 3.5208 | 0.8802 | [−3.4386, +0.3136] |

Agent 1 的 K=5 有七集出現不同回報，正負抵銷後平均差為零。相同的平均值可同時出現在 greedy 決策全相同的留出序列，也可出現在已產生動作及逐集回報差的情況。Agent 1 前四集的回報平均與第一階段逐項相同，擴增至 16 集後 K=5 從 −1.25 變成 0，K=20 從 +1.25 變成 −1.25。Pilot 所有條件式區間均包含 0。每列的 episode 都依附同一訓練狀態，不能當成獨立 checkpoint。CPU 時間寫入 JSON／CSV，Agent 5 的 rollout 耗時在本次執行中較高，未做標準化計時或基準對照。

## 研究判斷與下一個最小實驗

本次可量測兩種目標的首次更新差、後續動作差與逐集回報波動。正常 Agent 5 在 K=20 也出現負 Δ，幅度大於 Agent 1。這些觀測尚不足以區分正常與惡意角色，或支持用 Δ 的正負直接作決策。此階段沒有真實的 False Positive 可估計誤判時的替換效應，也沒有完成 HDBSCAN Only 與 Causal-Assisted Decision 的比較。

下一個最小實驗可先固定現有設計，使用獨立 seeds 41 和 53，在 K=0、5 測量兩種目標，各做 16 集配對。每個 seed／更新前狀態是一個訓練重複單位，episode 用來估計條件式回報波動。分別呈現每個 seed 和 K 的結果，並保留 HDBSCAN 自然出現的拒絕事件。若要估計方向性位移的獨立訓練效果，可另設 detached Q_center 對 detached Q_adv 的值控制實驗，既有 Keep／Replace 的定義維持原樣。Pilot 用於規劃，獨立資料才用於後續驗證。

## 原始資料與圖表

- [Pilot JSON](../pymarl2_BC/results/causal_probe_stage2.json) · [Pilot CSV](../pymarl2_BC/results/causal_probe_stage2.csv) · [Smoke JSON](../pymarl2_BC/results/causal_probe_stage2_smoke.json)
- [正常與惡意目標的 Δ](../pymarl2_BC/results/causal_probe_stage2_figures/return_by_target.png) · [各 K 的 Δ](../pymarl2_BC/results/causal_probe_stage2_figures/return_by_k.png) · [參數、動作與回報](../pymarl2_BC/results/causal_probe_stage2_figures/parameters_actions_returns.png)

Pilot 六列的逐集差、CSV 配對資料與 JSON 一致，三個 PNG 均通過解碼驗證。第一階段兩個 JSON 的 SHA-256 與執行前相同。
