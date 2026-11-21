# CoBRA Stage 3 因果證據驗證報告

目標是在 Stag Hunt／QMIX 的固定 Replay 條件下，區分替換數值、目標梯度及 Advanced Attack 的方向位移，再用獨立 seeds 檢查結果。共識資料流、Stake 與未來 evidence contract 另見 [共識接入稽核](CoBRA_Consensus_Causal_Integration_Audit.md)。

## Stage 2 的基準與限制

第一階段兩個 JSON 與第二階段 JSON／CSV 皆存在。Stage 2 只有 seed 23 的主要 Pilot。Agent 1、5 在 K=20 的 Δ 分別是 −1.25 與 −1.5625，條件式 95% 區間分別約 [−3.3138,0.8138] 與 [−3.4386,0.3136]。正常 Operational Keep 的目標位置有梯度，兩個 Replace 和惡意 Keep 的目標位置皆已 detach。原始 HDBSCAN 在該次離線提交全放行，沒有 False Positive；尚缺公平的偵測比較及端到端共識成本。 [Stage 2 報告](CoBRA_Causal_Probe_Stage2_Report.md)

## 原始資料流與最小修改

- NMAC／NRNNAgent 逐時間步產生 [B,N,A]，Learner 組成 [B,T,N,A]。攻擊前目標 Q 為 Q_raw。原始 Advanced Attack 以正常 Agent 平均 Q_center 為中心，Q_adv=Q_center−λ sign(Q_center)，保留原本 [0,20] 八次二分、半徑 1.5、traitor_ids=[1]、sgn、無 noise。覆寫 slice 時 detach。正常目標的提交沿用 Q_raw 和原梯度。Q_median 以排除目標與惡意 ID 的正常提交逐元素取中位數，偶數取中央兩值平均，同時 detach。當 λ=0，Q_adv 是 honest mean，原始網路輸出仍可能被覆寫。
- Online gather 在 [B,T−1,N,A] 選 replay actions 成 [B,T−1,N]。nmix.Mixer 以 state 產生權重並算 [B,T−1,1]。Learner 以原有 Online 提交張量選 Double-Q 動作，Target MAC 與 Target Mixer 在 no_grad 下建立 TD targets。有效步的 masked TD loss backward、裁剪後才進 Adam。此處只改 Online gather 的輸入，首次 targets 逐元素相同。
- UpdateProbe.intervene 新增 detach_target 與 center。兩種操作先 clone 原張量，再覆寫單一目標切片。未覆寫的 Agent 仍沿原圖連接，不會將整份提交 detach；既有 keep、noop、replace 走原路。 [causal_intervention.py](../pymarl2_BC/src/causal_intervention.py)
- run_causal_stage3.py 使用 Stage 2 的 prepare、branch、update、evaluate、compare_actions 與 classify。check_noop 比對 forward、梯度、四個網路與 Adam state。run_seed 先完成 snapshot、TD target、Mixer 和 Replay 檢查，再執行評估；在相同目標上重用已驗證等價的分支。Snapshot 複製 Online MAC／Mixer、Target MAC／Mixer、Adam、Learner counters 並恢復 Python／NumPy／Torch RNG。原始 Learner 每次更新重建 recurrent hidden state。首批與 K 次更新的 Replay SHA-256 逐次檢查，後續用沒有 first_update 的 probe。branch_for_evaluation 保存每個 K 的獨立 MAC 和參數副本供後續比較。每個 seed 的 HDBSCAN 僅在相同 submission 執行一次。main 控制 CPU、驗證輸出路徑、寫 JSON／CSV 與計算本地 evidence 雜湊。 [Stage 3 runner](../pymarl2_BC/src/run_causal_stage3.py)
- test_causal_stage3.py 新增兩項測試，檢查單一目標 detach，以及 center 的梯度無法流到參考。nq_learner.py、原始攻擊、Mixer、HDBSCAN、Median Replacement、Go 和 Stake settlement 均無 Stage 3 修改。 [兩項測試](../pymarl2_BC/src/test_causal_stage3.py)

## 比較模式

| comparison_mode | 左分支 | 右分支 |
|---|---|---|
| operational_keep_replace | 原始提交及其梯度語意 | detached Q_median |
| value_only_keep_replace | 只將目標的提交 detach | detached Q_median |
| gradient_only_control | Agent 5 的 Q_raw，保留目標梯度 | 同一 Q_raw，切斷目標梯度 |
| directional_attack_contrast | detached Q_adv | detached Q_center |

delta_return 永遠為當列左分支減右分支，可用 comparison_mode、left_branch、right_branch 與 delta_definition 辨識。Operational 和 Value-only 在惡意目標上先驗證等價，再共用軌跡。Benign Operational 包含數值與直接梯度路徑改變；不同效應的大小與交互作用不能以 L2 或平均回報直接相加。其他 Agent 的梯度連結維持相同，整體 loss 隨替換值改變時，其實際梯度數值仍可能不同。共享 MAC 權重亦可透過其他 Agent 更新。

## 執行與驗證

CPU，seed 41／53，warmup 40，batch size 2、8 個 replay episodes，K=0／5，每組 16 個配對 episode。當次 HDBSCAN 使用原始攤平的攻擊提交。每組共用獨立於訓練的四條觀測序列來計算 action disagreement。Gradient-only 只在 seed 41，Directional 在兩個獨立 seed 都有執行。K=0 表示已完成一次干預更新。後續禁止新攻擊或替換。

五項既有測試及兩項新單元測試全部通過。Seed 41 的 K=0 smoke 每組一個評估 episode，涵蓋四種模式。另以 seed 23／warmup 5 實際取得 λ=0，方向對照的數值、梯度、Optimizer 更新與同 seed 的單集回報完全相同，且該配置的 Operational 首批 Replay hash、Q_tot、TD loss、梯度、參數差與第一階段逐項相同。正式非同步輪的 episode 201 對照驗證四個網路、Adam state 和 target refresh 完全一致。正式同步輪與 Go 端點未實跑。

```powershell
$env:MPLCONFIGDIR = Join-Path (Get-Location) '.causal-venv/matplotlib-cache'
.\.causal-venv\Scripts\python.exe pymarl2_BC/src/test_causal_intervention.py
.\.causal-venv\Scripts\python.exe pymarl2_BC/src/test_causal_stage3.py
.\.causal-venv\Scripts\python.exe pymarl2_BC/src/run_causal_stage3.py --output pymarl2_BC/results/causal_probe_stage3_smoke.json --seeds 41 --k 0 --eval-episodes 1
.\.causal-venv\Scripts\python.exe pymarl2_BC/src/run_causal_stage3.py --output pymarl2_BC/results/causal_probe_stage3_zero_control.json --seeds 23 --warmup 5 --k 0 --eval-episodes 1 --expect-zero
.\.causal-venv\Scripts\python.exe pymarl2_BC/src/run_causal_stage3.py --output pymarl2_BC/results/causal_probe_stage3.json --csv pymarl2_BC/results/causal_probe_stage3.csv --seeds 41 53 --warmup 40 --k 0 5 --eval-episodes 16
```

Runner 會拒絕覆寫既有輸出，重跑時使用新的 JSON／CSV 路徑。工作區沒有可供 Git 辨識的 metadata，前後比較以原始資料 SHA-256 核對。

## HDBSCAN 原始判定

| 提交 | 惡意 Agent 所在群 | 放行依據 |
|---|---|---|
| Stage 2 診斷，seed 23 | [1,2,3,5]，大小 4 | 與 [0,4,6,7] 同樣超過原始門檻 3，直接放行。 |
| Stage 2 診斷，seed 11 | [1,7]，大小 2 | deviation 約 6.158 > 0，但 compactness 分數約 5.577 > 0.00003，未滿足緊密條件。 |
| Stage 3，seed 41 | [1,2,4,7]，大小 4 | 超過門檻 3，直接放行。Agent 5 是唯一 noise／安全參考。 |
| Stage 3，seed 53 | [1,2]，大小 2 | deviation 約 9.532 > 2.781，但 compactness 分數約 6.998 > 1.668，未滿足緊密條件。無 noise，安全參考為 [0,6]。 |

只有一個安全參考時無成對距離，原函式將 mean_safe_dist 設成 0.0001，乘上 0.3 後 compactness 門檻為 0.00003。此時群內最大距離必須非常接近零才能通過緊密條件，小群即使有明顯偏差也可能放行。所有標籤、群集、參考、分數、理由及逐 Agent 判定保留於 HDBSCAN event。Stage 3 兩份不同提交均接受全部八個 Agent，只有兩次篩選事件，觀測 FNR=2/2、FPR=0/14。沒有自然 False Positive，這些是離線診斷事件。

## 獨立 seed 實測

兩個 seed 都有方向性位移。Seed 41 的 λ 平均為 0.232031，388/400 個有效步 λ 為正；seed 53 的平均為 0.187305，398/400 步為正。兩個 seed 都按預定配置納入。

表中 Δ 為左分支減右分支。A 為 Operational，B 為 Value-only，C 為 Gradient-only，D 為 Directional。每點有 16 個逐集配對。

| Seed | Agent | 模式 | K=0 Δ | K=0 動作分歧 | K=5 Δ | K=5 動作分歧 | K=5 95% 條件式區間 |
|---:|---:|---|---:|---:|---:|---:|---|
| 41 | 1 | A | 0 | 0% | 0 | 0.609% | [−2.5740, 2.5740] |
| 41 | 1 | B | 0 | 0% | 0 | 0.609% | [−2.5740, 2.5740] |
| 41 | 5 | A | −0.6250 | 0% | −0.3125 | 0.031% | [−2.9713, 2.3463] |
| 41 | 5 | B | −0.6250 | 0% | 0 | 0.047% | [−2.7517, 2.7517] |
| 41 | 5 | C | 0 | 0% | −0.3125 | 0.078% | [−0.9786, 0.3536] |
| 41 | 1 | D | 0 | 0% | +0.3125 | 0.609% | [−2.1619, 2.7869] |
| 53 | 1 | A | +0.3125 | 0.344% | 0 | 0% | [0, 0] |
| 53 | 1 | B | +0.3125 | 0.344% | 0 | 0% | [0, 0] |
| 53 | 5 | A | −0.3125 | 0.375% | 0 | 0% | [0, 0] |
| 53 | 5 | B | −0.6250 | 0.094% | 0 | 0% | [0, 0] |
| 53 | 1 | D | 0 | 0.281% | 0 | 0% | [0, 0] |

所有 22 筆條件式區間都涵蓋零。區間 [0,0] 表示這組抽到的 episode 配對差全為零。Seed 41 的惡意 Operational 在 K=5 仍有 50% 配對回報差異，平均絕對差為 3.125，正負抵銷後 Δ 為零。這說明相同均值可伴隨可觀察的策略或回報差異。訓練重複單位為 seed，共兩個。Agent、K、stage 3 各模式與逐集回報均共享部分狀態或軌跡，不能作獨立訓練樣本。

### 首更新的數值與梯度

| Seed | Agent | 模式 | chosen-Q 平均絕對差 | Q_tot 差 | TD loss 差 | 梯度 L2 差 | 參數 L2 差 |
|---:|---:|---|---:|---:|---:|---:|---:|
| 41 | 1 | A／B | 0.227217 | −0.038473 | +0.003276 | 0.211661 | 0.015215 |
| 41 | 5 | A | 0.044573 | −0.000824 | −0.000731 | 0.051828 | 0.006026 |
| 41 | 5 | B | 0.044573 | −0.000824 | −0.000731 | 0.036608 | 0.004037 |
| 41 | 5 | C | 0 | 0 | 0 | 0.034507 | 0.004424 |
| 41 | 1 | D | 0.232031 | −0.039333 | +0.003936 | 0.210499 | 0.014945 |
| 53 | 1 | A／B | 0.227364 | −0.026123 | +0.001185 | 0.130166 | 0.013002 |
| 53 | 5 | A | 0.061204 | +0.005393 | −0.000456 | 0.024786 | 0.003680 |
| 53 | 5 | B | 0.061204 | +0.005393 | −0.000456 | 0.021859 | 0.002306 |
| 53 | 1 | D | 0.187305 | −0.022152 | +0.001194 | 0.109940 | 0.011453 |

**Q1，數值與梯度。** 正常 Agent 的 A／B 首次 Q_tot 和 loss 相同，梯度及參數差異大小不同。C 在相同 forward 下也改變梯度與參數，且 seed 41 的 K=5 Δ 為 −0.3125。兩個機制可獨立量測，目前無法估計可泛化的效應比例。

**Q2，方向性位移。** 兩個獨立 seed 都觀察到負的首次 Q_tot 差、正的 TD loss 差及非零參數差。K=5 回報為 +0.3125 與 0，沒有重現回報方向。λ=0 的獨立 smoke 重現數值、梯度、參數和逐集回報完全相同。

**Q3，辨識能力。** 惡意目標首更新的參數差較大，且兩種目標的 Oracle 參考集合、數值距離和位置皆不同。正常目標有負 Δ，惡意目標沒有重現穩定負 Δ。這兩個訓練 seed 不足以支持 Causal-Assisted Detection 或制定拒絕門檻。

**Q4，漏判原因。** Seed 41 是群集大小直接放行，seed 53 是小群集未過緊密條件。原始規則與 HDBSCAN 診斷保持一致。

**Q5／Q6，共識及 Stake。** Learner 有等待 Q 回覆的能力，但現有回覆未綁定同一 submission 的已驗證證據，連結至 Go node 的可核驗身份映射亦缺席。以現行數字 ID 結算可能誤懲罰及影響後續選角。 [共識稽核](CoBRA_Consensus_Causal_Integration_Audit.md)

## 本地運算成本

以下取同一 CPU 的 Agent 1 Operational 路徑。Clone 計時包含狀態檢查與 RNG 恢復。首更新與 K 次額外更新包含 Mixer／Replay 檢查。評估是當前 K 的兩分支 rollout 加總。K=5 的數字沒有重計先前 K=0 的評估。

| Seed | 評估集數／分支 | K | 每分支 Clone 秒 | 每分支首更新秒 | 每分支額外更新秒 | 兩分支評估秒 |
|---:|---:|---:|---|---|---|---:|
| 41 smoke | 1 | 0 | 0.044–0.052 | 0.689–0.713 | 0 | 6.47 |
| 41 | 16 | 0 | 0.043–0.048 | 0.659–0.688 | 0 | 103.01 |
| 41 | 16 | 5 | 0.043–0.048 | 0.659–0.688 | 3.073–3.277 | 106.10 |
| 53 | 16 | 0 | 0.045–0.046 | 0.617–0.654 | 0 | 98.50 |
| 53 | 16 | 5 | 0.045–0.046 | 0.617–0.654 | 3.218–3.343 | 108.18 |

HDBSCAN 單次耗時約 8.66／12.67 ms，完整輸出摘要序列化加 SHA-256 約 4.27 ms。此計時未包含正式快照傳輸與儲存，亦未計作完整 Pilot 總耗時。採相同協定的 Miner 本地候選可用上表估計；每位獨立重算的 Verifier 還需相當的雙分支運算及資料存取。**Q7。** 本次 rollout 佔主要成本。全面阻塞值得先做成本與吞吐量評估，網路、排隊、簽章及端到端 PBFT 延遲未實測。Shadow 及稀疏觸發是可先比較的候選，事後查核只影響後續審核。

## 下一個最小實驗與資料

優先在固定 K=0、5 和相同配對規格下，對新的兩個 training seeds 同時重做 Agent 5 Gradient-only、Value-only 與另一個預先指定的正常目標。沿用相同原始攻擊與 HDBSCAN，記錄自然發生的拒絕，遇到 λ=0 仍保留。這能檢查梯度效應能否跨 seed 及正常目標重現，也避免只用 Agent 5 代表所有正常角色。正式決策與收斂實驗另依共識稽核的規劃進行。

- [Stage 3 JSON](../pymarl2_BC/results/causal_probe_stage3.json) · [Stage 3 CSV](../pymarl2_BC/results/causal_probe_stage3.csv) · [配對回報圖](../pymarl2_BC/results/causal_probe_stage3_figures/contrasts_by_seed_and_k.png)
- [Seed 41 smoke](../pymarl2_BC/results/causal_probe_stage3_smoke.json) · [λ=0 控制](../pymarl2_BC/results/causal_probe_stage3_zero_control.json)

22 列的 16 集逐集差、JSON 與 CSV 均已核對。本地 evidence 雜湊可重算，PNG 可解碼，Stage 1／2 四個原始輸出雜湊與執行前一致。
