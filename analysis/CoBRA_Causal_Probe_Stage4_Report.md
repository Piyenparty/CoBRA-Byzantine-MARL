# CoBRA Stage 4 因果效應泛化與防禦參考評估

## 1. 實驗目的

Stage 1–3 已驗證受控 Q-value 干預會改變 QMIX 更新。Stage 3 在 seeds 41、53 量到方向性位移造成的首更新變化，正常 Agent 5 也會因梯度路徑改變而更新不同，但回報沒有穩定辨識方向。Stage 4 固定新增兩個訓練 seed 和正常目標 Agent 3，檢查效應是否重現，並比較 Oracle 和不使用 Ground Truth 的 HDBSCAN 參考。開跑前已核對早期檔案與 Stage 3 的 22 列結果。工作區缺少可辨識的 Git metadata，使用 SHA-256 核對早期結果。

[Stage 2 報告](CoBRA_Causal_Probe_Stage2_Report.md) · [Stage 3 報告](CoBRA_Causal_Probe_Stage3_Report.md) · [共識接入稽核](CoBRA_Consensus_Causal_Integration_Audit.md)

## 2. 實驗配置與改動

CPU、training seeds 67、79、clean warmup 40、Stag Hunt 八名 Agent、六個動作、episode limit 200、Replay Episodes 8、Batch Size 2。首更新 Q-value 張量為 [2,200,8,6]，gather 後 Mixer 輸入 [2,200,8]。按模式在首次更新干預，K=0、5；每點 16 集配對。Agent 1 是惡意目標，Agent 3、5 為事前指定正常對照。Seed 97 保留給後續。Advanced Attack 仍用 traitor_ids=[1]、sgn、use_noise=False、POISON_RADIUS_C=1.5，八次二分原範圍 [0,20]。

| 模式 | 左分支 | 右分支 | 執行範圍 |
|---|---|---|---|
| operational_keep_replace | 原始提交及其梯度 | Detached Oracle Median | 三目標，兩種子，K=0、5 |
| value_only_keep_replace | 只 detach 目標提交 | Detached Oracle Median | 三目標，兩種子，K=0、5 |
| gradient_only_control | 正常原值及其梯度 | 同一正常原值，只 detach 目標 | Agent 3、5，兩種子，K=0、5 |
| directional_attack_contrast | Detached Q_adv | Detached Q_center | Agent 1，兩種子首更新；單集 smoke 另有 K=0 rollout |

Stage 3 的 run_seed 加入只由 Stage 4 CLI 啟用的目標、診斷、分支重用與資料欄位。保留 Snapshot／Replay／Evaluation helper。共用 Keep 之前，先比較 Mixer input、Q_tot、TD targets、梯度、四個網路與 Adam state，惡意 Value-only Keep 也走同樣的等價檢查，smoke 再實際核對單集回報。原始攻擊、Learner、QMIX、HDBSCAN、Go 替換、PBFT、Stake 均無改動。

- [run_causal_stage3.py](../pymarl2_BC/src/run_causal_stage3.py) 的 run_seed 記錄兩種正常目標、四種模式、一次篩選事件與逐集統計。
- [causal_stage4.py](../pymarl2_BC/src/causal_stage4.py) 的 reference_diagnostics 比較三種參考規則，fingerprint 對四個模型、Adam、訓練計數、設定與 RNG 建立本地快照摘要。Replay 另有各 batch 雜湊。摘要未提供完整可下載快照。
- [run_causal_stage4.py](../pymarl2_BC/src/run_causal_stage4.py) 的 run_cpu_seed／main 控制獨立 CPU worker、拒絕覆寫、輸出 JSON／CSV 和彙總每份提交的偵測結果。
- [test_causal_stage4.py](../pymarl2_BC/src/test_causal_stage4.py) 覆蓋含惡意成員的 accepted leave-one-out、被拒絕才適用的原始替換，以及快照雜湊穩定性。
- [plot_causal_stage4.py](../pymarl2_BC/src/plot_causal_stage4.py) 的 draw 只從保存的 JSON 產生五張描述性圖。

## 3. 正確性與重跑

保留 Stage 3 的 Snapshot、Replay、RNG、No-op、Mixer forward hook、Target Network、首次 TD target 與 Optimizer 檢查。正常目標的兩分支共用完全相同的惡意提交。每個 Gradient-only 對照先驗證 chosen-Q、Q_tot、TD loss 和 TD targets 相同。主實驗只對每個 seed 的提交呼叫一次原始 HDBSCAN。主要結果的 Q-vector 距離取首次有效步的平均 L2；Q_tot、TD loss、梯度取 K 所在更新，參數比較取該更新後。動作分歧以兩模型重播同一組留出序列計算。

```powershell
$env:MPLCONFIGDIR = Join-Path (Get-Location) '.causal-venv/matplotlib-cache'
foreach ($phaseTest in 'test_causal_intervention.py','test_causal_stage3.py','test_causal_stage4.py') {
  .\.causal-venv\Scripts\python.exe "pymarl2_BC/src/$phaseTest"
}
.\.causal-venv\Scripts\python.exe pymarl2_BC/src/run_causal_stage4.py --output pymarl2_BC/results/causal_probe_stage4_smoke.json --seeds 67 --targets 1 3 5 --warmup 40 --k 0 --eval-episodes 1 --directional-returns
.\.causal-venv\Scripts\python.exe pymarl2_BC/src/run_causal_stage4.py --output pymarl2_BC/results/causal_probe_stage4.json --csv pymarl2_BC/results/causal_probe_stage4.csv --seeds 67 79 --targets 1 3 5 --warmup 40 --k 0 5 --eval-episodes 16 --workers 2
.\.causal-venv\Scripts\python.exe pymarl2_BC/src/plot_causal_stage4.py --input pymarl2_BC/results/causal_probe_stage4.json --output-dir pymarl2_BC/results/causal_probe_stage4_figures
```

重跑時為 runner 提供新的輸出路徑。

## 4. 原始替換語意

Oracle 排除目標和已知惡意 Agent。HDBSCAN 候選只從 accepted 排除目標，因此若惡意 Agent 已獲接受，仍可能保留在其他目標的參考中。兩者都比較未中心化的提交值。Stage 4 的數值診斷沿用 Bridge 對非有限值的清理及 Python sideband 的 float64 中位數。原始 sideband 對整個 accepted 集合取中位數，Go 轉送 accepted IDs 和 clean_q_values，Learner 只在同步回覆中替換 rejected Agent；全接受時就不覆寫任何 Agent。本文將該規則套到同一離線篩選結果，正式共識與替換未執行。

[HDBSCAN 中位數來源](../biscotti/DistSys/our_defense_aggregator.py#L257) · [Learner 替換位置](../pymarl2_BC/src/learners/nq_learner.py#L380)

## 5. 原始 HDBSCAN 偵測

| Seed | 群集 | Noise IDs | Safe Reference IDs | 含惡意 Agent 的放行理由 |
|---:|---|---|---|---|
| 67 | [0,4,5]、[1,3]、[2,6,7] | [] | [0,4,5] | [1,3] 偏差約 9.1341 > 4.7491，但群內距離 6.3804 > 緊密門檻 1.3260，因此未符合拒絕的兩個條件。 |
| 79 | [4,5]、[0,2]、[3,6,7] | [1] | [1] | Agent 1 是唯一 noise，被原始規則直接列入安全參考。單一參考的平均距離 fallback 為 0.0001，緊密門檻 0.00003。 |

兩次獨立離線提交都全體接受。Ground Truth 為每次一名 Malicious、七名 Benign，總計 TP=0、FP=0、TN=14、FN=2，FNR=2/2，FPR=0/14。模式、目標與 K 不重複計數。本次小規模模擬未觀察到自然 False Positive，尚無法分析正常節點被拒絕後的因果替換效果。離線 HDBSCAN Probe 沒有觸發正式 PBFT 共識。

## 6. 各 Agent、Seed 與 Mode 的結果

A、B、C 分別為 Operational、Value-only、Gradient-only。R、Δ、SD、SE 以環境 reward 單位計，SD 為 16 個逐集差的樣本標準差，SE 為 SD／√16。非零率的正／負是逐集計數。動作分歧分母為 6,400 個有效決策。梯度 L2 為 clipping 前的兩分支差。

### Seed 67

| Agent | 模式 | K | R_left / R_right | Δ | SD / SE | 95% 配對區間 | 絕對差均值 | 非零率（正 / 負） | 動作分歧 | 梯度 / 參數 L2 |
|---:|:---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 1 | A | 0 | 20.6250 / 20.6250 | 0.0000 | 0.0000 / 0.0000 | [0.0000, 0.0000] | 0.0000 | 0.00% (0 / 0) | 0.000% | 0.03054 / 0.00688 |
| 1 | A | 5 | 20.6250 / 20.6250 | 0.0000 | 0.0000 / 0.0000 | [0.0000, 0.0000] | 0.0000 | 0.00% (0 / 0) | 0.000% | 0.00697 / 0.02748 |
| 1 | B | 0 | 20.6250 / 20.6250 | 0.0000 | 0.0000 / 0.0000 | [0.0000, 0.0000] | 0.0000 | 0.00% (0 / 0) | 0.000% | 0.03054 / 0.00688 |
| 1 | B | 5 | 20.6250 / 20.6250 | 0.0000 | 0.0000 / 0.0000 | [0.0000, 0.0000] | 0.0000 | 0.00% (0 / 0) | 0.000% | 0.00697 / 0.02748 |
| 3 | A | 0 | 20.6250 / 20.6250 | 0.0000 | 0.0000 / 0.0000 | [0.0000, 0.0000] | 0.0000 | 0.00% (0 / 0) | 0.000% | 0.04273 / 0.00678 |
| 3 | A | 5 | 20.6250 / 20.6250 | 0.0000 | 0.0000 / 0.0000 | [0.0000, 0.0000] | 0.0000 | 0.00% (0 / 0) | 0.000% | 0.01030 / 0.02377 |
| 3 | B | 0 | 20.6250 / 20.6250 | 0.0000 | 0.0000 / 0.0000 | [0.0000, 0.0000] | 0.0000 | 0.00% (0 / 0) | 0.000% | 0.00806 / 0.00266 |
| 3 | B | 5 | 20.6250 / 20.6250 | 0.0000 | 0.0000 / 0.0000 | [0.0000, 0.0000] | 0.0000 | 0.00% (0 / 0) | 0.000% | 0.00117 / 0.01138 |
| 5 | A | 0 | 20.6250 / 20.6250 | 0.0000 | 0.0000 / 0.0000 | [0.0000, 0.0000] | 0.0000 | 0.00% (0 / 0) | 0.000% | 0.03342 / 0.00681 |
| 5 | A | 5 | 20.6250 / 20.6250 | 0.0000 | 0.0000 / 0.0000 | [0.0000, 0.0000] | 0.0000 | 0.00% (0 / 0) | 0.000% | 0.01146 / 0.02824 |
| 5 | B | 0 | 20.6250 / 20.6250 | 0.0000 | 0.0000 / 0.0000 | [0.0000, 0.0000] | 0.0000 | 0.00% (0 / 0) | 0.000% | 0.01025 / 0.00252 |
| 5 | B | 5 | 20.6250 / 20.6250 | 0.0000 | 0.0000 / 0.0000 | [0.0000, 0.0000] | 0.0000 | 0.00% (0 / 0) | 0.000% | 0.00197 / 0.01419 |
| 3 | C | 0 | 20.6250 / 20.6250 | 0.0000 | 0.0000 / 0.0000 | [0.0000, 0.0000] | 0.0000 | 0.00% (0 / 0) | 0.000% | 0.03964 / 0.00594 |
| 3 | C | 5 | 20.6250 / 20.6250 | 0.0000 | 0.0000 / 0.0000 | [0.0000, 0.0000] | 0.0000 | 0.00% (0 / 0) | 0.000% | 0.00930 / 0.02100 |
| 5 | C | 0 | 20.6250 / 20.6250 | 0.0000 | 0.0000 / 0.0000 | [0.0000, 0.0000] | 0.0000 | 0.00% (0 / 0) | 0.000% | 0.03479 / 0.00673 |
| 5 | C | 5 | 20.6250 / 20.6250 | 0.0000 | 0.0000 / 0.0000 | [0.0000, 0.0000] | 0.0000 | 0.00% (0 / 0) | 0.000% | 0.01312 / 0.02488 |

### Seed 79

| Agent | 模式 | K | R_left / R_right | Δ | SD / SE | 95% 配對區間 | 絕對差均值 | 非零率（正 / 負） | 動作分歧 | 梯度 / 參數 L2 |
|---:|:---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 1 | A | 0 | 18.4375 / 18.4375 | 0.0000 | 1.8257 / 0.4564 | [-0.9729, 0.9729] | 0.6250 | 12.50% (1 / 1) | 0.000% | 0.10465 / 0.01306 |
| 1 | A | 5 | 17.1875 / 16.5625 | 0.6250 | 1.7078 / 0.4270 | [-0.2850, 1.5350] | 0.6250 | 12.50% (2 / 0) | 0.000% | 0.00503 / 0.03759 |
| 1 | B | 0 | 18.4375 / 18.4375 | 0.0000 | 1.8257 / 0.4564 | [-0.9729, 0.9729] | 0.6250 | 12.50% (1 / 1) | 0.000% | 0.10465 / 0.01306 |
| 1 | B | 5 | 17.1875 / 16.5625 | 0.6250 | 1.7078 / 0.4270 | [-0.2850, 1.5350] | 0.6250 | 12.50% (2 / 0) | 0.000% | 0.00503 / 0.03759 |
| 3 | A | 0 | 18.4375 / 18.7500 | -0.3125 | 1.2500 / 0.3125 | [-0.9786, 0.3536] | 0.3125 | 6.25% (0 / 1) | 0.000% | 0.02333 / 0.00347 |
| 3 | A | 5 | 17.1875 / 17.1875 | 0.0000 | 1.8257 / 0.4564 | [-0.9729, 0.9729] | 0.6250 | 12.50% (1 / 1) | 0.016% | 0.00268 / 0.01347 |
| 3 | B | 0 | 18.4375 / 18.7500 | -0.3125 | 1.2500 / 0.3125 | [-0.9786, 0.3536] | 0.3125 | 6.25% (0 / 1) | 0.000% | 0.01289 / 0.00243 |
| 3 | B | 5 | 16.8750 / 17.1875 | -0.3125 | 2.2127 / 0.5532 | [-1.4915, 0.8665] | 0.9375 | 18.75% (1 / 2) | 0.000% | 0.00155 / 0.01065 |
| 5 | A | 0 | 18.4375 / 18.4375 | 0.0000 | 1.8257 / 0.4564 | [-0.9729, 0.9729] | 0.6250 | 12.50% (1 / 1) | 0.016% | 0.04497 / 0.00621 |
| 5 | A | 5 | 17.1875 / 17.1875 | 0.0000 | 2.5820 / 0.6455 | [-1.3758, 1.3758] | 1.2500 | 25.00% (2 / 2) | 0.000% | 0.00270 / 0.01817 |
| 5 | B | 0 | 18.4375 / 18.4375 | 0.0000 | 0.0000 / 0.0000 | [0.0000, 0.0000] | 0.0000 | 0.00% (0 / 0) | 0.016% | 0.02544 / 0.00487 |
| 5 | B | 5 | 17.1875 / 17.1875 | 0.0000 | 0.0000 / 0.0000 | [0.0000, 0.0000] | 0.0000 | 0.00% (0 / 0) | 0.000% | 0.00367 / 0.01338 |
| 3 | C | 0 | 18.4375 / 18.4375 | 0.0000 | 1.8257 / 0.4564 | [-0.9729, 0.9729] | 0.6250 | 12.50% (1 / 1) | 0.000% | 0.01525 / 0.00216 |
| 3 | C | 5 | 17.1875 / 16.8750 | 0.3125 | 2.2127 / 0.5532 | [-0.8665, 1.4915] | 0.9375 | 18.75% (2 / 1) | 0.016% | 0.00137 / 0.00784 |
| 5 | C | 0 | 18.4375 / 18.4375 | 0.0000 | 1.8257 / 0.4564 | [-0.9729, 0.9729] | 0.6250 | 12.50% (1 / 1) | 0.000% | 0.02925 / 0.00361 |
| 5 | C | 5 | 17.1875 / 17.1875 | 0.0000 | 2.5820 / 0.6455 | [-1.3758, 1.3758] | 1.2500 | 25.00% (2 / 2) | 0.000% | 0.00226 / 0.01388 |

### 正常與惡意效應

- Seed 67 的 16 列 Δ 與固定留出動作分歧均為 0，即使每列的參數差均非零。Seed 79 的數個對照有逐集差或回報差，留出動作分歧最多是 1/6,400。評估 rollout 可能走到留出序列未涵蓋的狀態，這是解讀該差異的一個可能原因。
- 固定目標梯度後，Agent 1 在 K=5 的兩個 Δ 為 0、+0.6250，Agent 3 為 0、−0.3125，Agent 5 都是 0。由正常目標得到的負值無法支持將負 Δ 用作拒絕訊號。在惡意目標，A、B 的數值與梯度檢查後共用同一軌跡。正常目標在 A、B 有時同回報、有時不同，例如 seed 79、Agent 3、K=5 為 0 和 −0.3125。
- 首次 Value-only Q-vector L2 距離，Agent 1 為 0.39554／0.38981，Agent 3 為 0.30301／0.34722，Agent 5 為 0.24468／0.21925（seed 67／79）。本批 Agent 1 的距離和 Value-only 參數差都較大。不同目標位置與 Oracle 參考集合也不同，少量樣本不足以把此排序當成分類證據。相同 Q 距離下，正常 Agent 的 Operational 和 Value-only 也可有不同的梯度或參數差。
- 各 K 的 Q_tot 與 TD loss 完整數值保存於 JSON／CSV；所有 A／B 的首更新 Q_tot 與 TD loss 差均非零。圖 3 僅展示描述性散點。

## 7. Gradient-only 泛化

| Seed | 正常 Agent | K=0 梯度 L2 | K=0 參數 L2 | K=0 Δ | K=5 Δ |
|---:|---:|---:|---:|---:|---:|
| 67 | 3 | 0.03964 | 0.00594 | 0 | 0 |
| 67 | 5 | 0.03479 | 0.00673 | 0 | 0 |
| 79 | 3 | 0.01525 | 0.00216 | 0 | +0.3125 |
| 79 | 5 | 0.02925 | 0.00361 | 0 | 0 |

四組的首次 Q、Q_tot、TD loss 與 TD targets 一致，梯度、參數皆有差異。效應跨兩個正常目標和兩個 seed 重現，但四組都沒有 K=0 非零回報，K=5 只有 seed 79、Agent 3 為正。Stage 2 的正常目標 Operational 負 Δ 可能部分涉及梯度路徑，這組實驗不能識別它的占比，也不能將 Operational 與兩個控制量作通用加法。

## 8. Directional Attack 首更新

| Seed | λ_mean | λ_max | λ>0 | Q_adv 對 Q_center 平均 L2 | Q_tot 差 | TD loss 差 | 梯度 L2 | 參數 L2 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 67 | 0.174414 | 0.312500 | 383/400（95.75%） | 0.42723 | −0.01426 | +0.00327 | 0.03189 | 0.00681 |
| 79 | 0.152930 | 0.312500 | 392/400（98.00%） | 0.37460 | −0.01570 | +0.00104 | 0.09973 | 0.01230 |

兩個種子首次方向一致，延續 Stage 3 首更新的觀察。每個 λ=0 的時間位置均檢查該處 Q_adv 等於 Q_center，但本輪沒有整個有效 batch λ=0 的新 seed。完整 λ=0 更新等價先前由 Stage 3 控制驗證。Stage 4 的 seed 67 smoke 有一次 K=0 單集 Δ=0。主實驗將評估資源放在 A／B／C，未跑 Directional 的 16 集回報及 K=5，因此無法以本輪判斷方向性位移的回報方向。

## 9. Oracle 與 HDBSCAN 參考

兩份 accepted 都是 [0,1,2,3,4,5,6,7]，各目標的集合如下。距離只計有效 400 步的逐步 Q-vector L2 平均。

| Target | Oracle IDs | HDBSCAN leave-one-out IDs | 候選含惡意 | Seed 67 中位數距離 | Seed 79 中位數距離 | 原始規則 |
|---:|---|---|---|---:|---:|---|
| 1 | [0,2,3,4,5,6,7] | [0,2,3,4,5,6,7] | 否 | 0 | 0 | Keep |
| 3 | [0,2,4,5,6,7] | [0,1,2,4,5,6,7] | 是 | 0.10130 | 0.01702 | Keep |
| 5 | [0,2,3,4,6,7] | [0,1,2,3,4,6,7] | 是 | 0.06219 | 0.09912 | Keep |

Agent 1 的候選集合在兩批恰好等於 Oracle，因為 leave-one-out 排除了目標本身。Agent 3、5 的候選集合均含已漏判的惡意 Agent 1，中位數距離大小隨 seed 與目標改變。Oracle Replace 是受控假設分支。HDBSCAN leave-one-out 只做候選數值診斷，未執行 K-step；原始規則在兩批皆會 Keep，並未進行正式替換。

## 10. 不確定性與運算成本

32 列配對 t 區間均涵蓋 0。全零區間表示抽到的 16 組 episode 差全為零。不同 K、Agent、模式及 episode 共用各自的訓練 seed，因此訓練層的獨立樣本只有兩個。本研究沒有設定門檻或使用探索性 ROC-AUC 驗證分類。

選用同一執行中的 Agent 1 Operational 作成本樣本。首更新與額外訓練包含 probe 檢查，評估只計該 K 的雙分支 rollout，沒有再加其他 K 的 rollout。兩個 CPU worker 同時運行，這些是各分支的本機牆鐘時間。

| Seed | K | 每分支 Clone 秒 | 每分支首更新秒 | 每分支額外更新秒 | 16 集雙分支評估秒 | 單次 HDBSCAN 毫秒 |
|---:|---:|---|---|---|---:|---:|
| 67 | 0 | 0.044–0.048 | 0.678–0.705 | 0 | 99.91 | 12.76 |
| 67 | 5 | 0.044–0.048 | 0.678–0.705 | 3.333–3.364 | 96.29 | 12.76 |
| 79 | 0 | 0.045–0.052 | 0.669–0.697 | 0 | 106.82 | 9.86 |
| 79 | 5 | 0.045–0.052 | 0.669–0.697 | 3.292–3.373 | 105.72 | 9.86 |

同 seed 的 HDBSCAN 時間只量一次。各列 timing 可追溯共用分支，不能將 32 列相加當作實際 CPU 成本。網路、Verifier 部署、完整共識延遲與長期收斂均未實測。

## 11. 驗證結論與下一步

- **已證實於本批。** 完成 32 列主比較與 2 組 Directional 首更新。10 項單元測試、9 組 smoke、正式非同步輪與 Target refresh 對照通過。兩個 worker 首次在預設沙箱因 Windows 管線權限出現 WinError 5，授權後以同指令完成。覆寫既有結果的負向測試依設計被拒絕。JSON／CSV、逐集差與正負計數核對，五張圖均可解碼，Stage 1–3 六份主要原始輸出的 SHA-256 未變。
- **初步觀察。** 正常目標的純梯度效應可跨種子與目標重現，方向攻擊首更新效應也重現。留出動作與回報變化較少，且受 seed 與目標影響。
- **證據不足。** 惡意辨識、穩定負回報、正式 FNR／FPR 改善與收斂改善。沒有自然 False Positive。
- **未實作／未執行。** 正式 HDBSCAN-derived 介入、Directional 主實驗 rollout、PBFT、Stake 改動或線上策略。
- **下一步。** 優先採方向 C，對原始 noise 安全參考與小群集等可記錄事件做預先定義的受觸發 Shadow 稽核。先在凍結協定後使用保留的 seed 97，並累積更多獨立訓練種子。可並行評估首更新與留出動作作低成本訊號，仍需獨立驗證及完整成本比較，暫不採阻塞共識或硬性拒絕門檻。

## 12. 教授摘要

本研究以兩個事前指定的獨立訓練種子 67、79，在固定 Replay、共同 TD target 與相同攻擊提交下，比較惡意 Agent 1 和正常 Agent 3、5 的反事實更新。四組 Gradient-only 對照在首更新的 Q 值、Q_tot 與 TD loss 完全一致，梯度及參數仍有差異，顯示正常節點的梯度效應可跨種子與目標重現。方向性攻擊也在兩個種子改變首更新，但本階段未完整量測其後續回報。Operational、Value-only 和 Gradient-only 共 32 組結果，所有逐集配對區間均涵蓋零；惡意目標未呈現穩定負回報，正常目標則可出現負值。兩次離線 HDBSCAN 均放行所有 Agent，seed 79 甚至把唯一 noise 的惡意 Agent 列為安全參考。當正常目標另以 accepted leave-one-out 建立候選參考時，漏判者也進入參考集合。全體放行在原始規則下不會觸發替換。每組雙分支回報評估約需百秒，現有證據適合先探索少量、受觸發的 Shadow 稽核，尚不足以設拒絕門檻或讓驗證阻塞正式共識。

## 13. 實驗產物

- [Stage 4 JSON](../pymarl2_BC/results/causal_probe_stage4.json) · [Stage 4 CSV](../pymarl2_BC/results/causal_probe_stage4.csv) · [Smoke JSON](../pymarl2_BC/results/causal_probe_stage4_smoke.json)
- [圖 1 各 Agent 與 Seed 的回報差](../pymarl2_BC/results/causal_probe_stage4_figures/01_delta_by_agent_seed.png)
- [圖 2 Gradient-only](../pymarl2_BC/results/causal_probe_stage4_figures/02_gradient_only.png)
- [圖 3 數值距離與學習效應](../pymarl2_BC/results/causal_probe_stage4_figures/03_q_distance_effect.png)
- [圖 4 參考集合與中位數](../pymarl2_BC/results/causal_probe_stage4_figures/04_reference_comparison.png)
- [圖 5 K-step 動作與回報](../pymarl2_BC/results/causal_probe_stage4_figures/05_action_return_by_k.png)
