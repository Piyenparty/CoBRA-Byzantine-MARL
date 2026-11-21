# CoBRA Stage 5 事件觸發式因果 Shadow Audit

## 研究目的與程式稽核

本輪在固定 Replay 的 Stag Hunt／QMIX 模擬中，用原始 HDBSCAN 資料挑選**值得查核的事件及候選**，再以非 Oracle 的 accepted leave-one-out 中位數做 Value-only 對照。候選標籤、深度稽核選擇和原始接受／拒絕皆分開保存。原始 Learner、Advanced Attack、HDBSCAN、Go PBFT、VRF 與 Stake Settlement 未改。Stage 2–4 的正常對照可出現梯度差或負回報，Stage 4 的兩個 seed 全體放行。這些是背景和開發案例。

Stage 4 的結果已保存 labels、noise IDs、safe IDs、cluster members、size、兩項原始 scores、thresholds 和 accepted IDs，足以實作 T1/T2/T3。原始大小自動放行條件為 size > threshold，用 reason=size_above_threshold 辨識。原始 compactness 是群內最大歐氏距離，緊密條件是 score < threshold，故本次 T3 採 score ≥ threshold，再加 deviation > threshold、群集不超過大小門檻以及最終 accepted。T1 要求唯一 noise ID 同時是唯一 safe ID，且獲接受。

正式路徑在 Learner 的 episode_num % 100 == 0 同步 Q submission。現行 Verifier 未收到完整模型／Replay。Stage 5 使用複製的 Learner 和既有 Offline Hook 取得原始攻擊提交，V3 的 capture 停在 Online gather 之前。快照及 Replay 都在本地重建，保存摘要而未輸出可下載的完整原始資料。 [Stage 2](CoBRA_Causal_Probe_Stage2_Report.md) · [Stage 3](CoBRA_Causal_Probe_Stage3_Report.md) · [Stage 4](CoBRA_Causal_Probe_Stage4_Report.md) · [共識接入稽核](CoBRA_Consensus_Causal_Integration_Audit.md)

## 凍結協定與配置

開發 seeds 67、79。獨立驗證 seeds 97、101、103，warmup 40；保留原本 Stag Hunt 八個 Agent、六個動作、episode limit 200、Replay Episodes 8、Batch Size 2。攻擊為 Advanced、Agent 1、sgn、無 noise injection、poison radius 1.5。K=0、5，每點 16 集。開發 smoke 採 K=0、1 集，與主驗證分開。

觸發優先 T1 > T3 > T2，同級按 Agent ID 上升排列，保存所有理由。每 seed 最多一名觸發目標、一名最低 ID 的未觸發控制。若所有 Agent 命中，控制缺席。不可用參考只記 reference_unavailable，維持原始決策。Ground Truth 在候選與首更新工作清單已決定後，才交給研究評估函式。

凍結前後的版本界線如下。

| 版本 | 開發修正 |
|---|---|
| v1 | 首次凍結。Tier 0 距離原先借用 Replay 的有效步遮罩。 |
| v2 | Tier 0 改成只讀提交張量，Tier 1 還是用有效步遮罩。 |
| v3 | 本地捕捉直接在原 Online gather hook 中止，避免一次額外的 reference-free Mixer／backward／Optimizer 更新。另量測留出資料收集。 |

三版的 triggers、優先序、budget、seeds 與評估協定相同。V1／V2 都只跑開發 smoke，後續 validate 遇來源雜湊不符被守衛拒絕，未讀取驗證 seed。只有最終 v3 使用於本輪驗證。

- v1 SHA-256：42ecae10acd56689592775329b274b1538d93c32644b9e4a6f030c0c55cc55d6。 [v1](../pymarl2_BC/results/causal_stage5_protocol_v1.json)
- v2 SHA-256：528cbffd56f81ae3319443d64e932365df22da07785d24d7d604774fbb54fa9a。 [v2](../pymarl2_BC/results/causal_stage5_protocol_v2.json)
- v3 protocol_hash：9323427590b43d828aafba8df894a078d60f2fe5da81ce72340e11be7d68fe4c。 [最終協定](../pymarl2_BC/results/causal_stage5_protocol.json) · [v3 同 bytes](../pymarl2_BC/results/causal_stage5_protocol_v3.json)

## 最小實作

- [causal_stage5.py](../pymarl2_BC/src/causal_stage5.py) 的 select_audit_candidates 只接受 observable diagnostics 與 accepted IDs。evaluate_candidates 獨立處理事後標籤。reference_median 只使用原始 accepted 提交，排除目標。遇非有限值或空集合回傳不可用。canonical_json／tensor_hash 負責本地證據編碼。
- [run_causal_stage5.py](../pymarl2_BC/src/run_causal_stage5.py) 的 make_protocol／source_hashes 凍結規則和來源檔。scan 對各 seed 先建立一次原始篩選及候選。SubmissionCapture 攔在既有 hook 後，未進入 Mixer 或更新。first_update／rollout 沿用 Stage 4 的 Snapshot、Replay、UpdateProbe、Evaluation、Held-out comparison，並保存正確性檢查及運算時間。measure_outcomes／summarize 事後統計每份提交的原始與候選分母。main 先寫事件、候選及 Tier 1，再執行高成本 rollout。
- [test_causal_stage5.py](../pymarl2_BC/src/test_causal_stage5.py) 驗證既有案例、邊界、budget、標籤隔離、參考與證據雜湊。原始 HDBSCAN 可選 diagnostics 開關在固定 fixture 上有相同 labels、accepted/rejected、回傳分數和中位數。
- [plot_causal_stage5.py](../pymarl2_BC/src/plot_causal_stage5.py) 的 draw 由輸出的 JSON 畫六張描述性圖。

兩條 Deep 分支分別 detach 目標 submitted Q 與 HDBSCAN-derived 中位數。只改 Online Mixer 路徑上的單一 target，保持其他 Agent 的 Q／梯度語意與首次 Double-Q TD targets。快照、Replay、RNG、No-op 和 Mixer input 經檢查。K 是首次干預後額外的更新次數。原始決策與原始替換雜湊皆獨立保存，所有影子結果的 shadow_decision_applied=false。

## 實際重跑命令

```powershell
$env:MPLCONFIGDIR = Join-Path (Get-Location) '.causal-venv/matplotlib-cache'
$stage5ProtocolV3 = 'pymarl2_BC/results/causal_stage5_protocol_v3.json'
.\.causal-venv\Scripts\python.exe pymarl2_BC/src/run_causal_stage5.py freeze --protocol $stage5ProtocolV3
.\.causal-venv\Scripts\python.exe pymarl2_BC/src/test_causal_stage5.py
.\.causal-venv\Scripts\python.exe pymarl2_BC/src/run_causal_stage5.py smoke --protocol $stage5ProtocolV3 --output-dir pymarl2_BC/results/causal_stage5_v3_smoke
.\.causal-venv\Scripts\python.exe pymarl2_BC/src/run_causal_stage5.py validate --protocol $stage5ProtocolV3 --output-dir pymarl2_BC/results
.\.causal-venv\Scripts\python.exe pymarl2_BC/src/plot_causal_stage5.py --input-dir pymarl2_BC/results --output-dir pymarl2_BC/results/causal_stage5_figures
```

凍結與寫入模式拒絕覆寫，重跑時沿用 v3 協定並提供新的輸出資料夾。若要重建凍結檔也須指定新的路徑。

開發 v1 同樣執行 freeze、test、smoke、validate，原 --protocol 使用結果目錄的 causal_stage5_protocol.json（該版已移至 _v1.json），--output-dir 為結果目錄。開發 v2 使用 causal_stage5_protocol_v2.json，smoke 的 --output-dir 為結果目錄下的 causal_stage5_v2_smoke，validate 的 --output-dir 為結果目錄。兩次 validate 皆在讀取任何驗證 seed 前拒絕。

## 原始判定、觸發與選樣

開發 smoke 重現 Stage 4 的 labels、accepted／rejected 與安全參考。Seed 67 的 T3 選 Agent 1，控制是 Agent 0；seed 79 的 T1 優先選 Agent 1，其他 Agent 皆中 T3，故無未觸發控制。三條開發稽核各完成 K=0 一集，證據雜湊可重新核對。v3 的六項單元測試通過。除比對 Stage 4 的保存結果外，沒有重跑 Stage 1–4 訓練矩陣。

| 驗證 Seed | 原始 Rejected | T1 候選 | T2 候選 | T3 候選 | 選入 triggered | 選入 control |
|---:|---|---|---|---|---|---|
| 97 | [] | [] | [0,1,2,3,4,5,6,7] | [] | 0 | 無，全部觸發 |
| 101 | [] | [] | [] | [0,2,4,5,6,7] | 0 | 1 |
| 103 | [] | [] | [3,4,5,7] | [0,1] | 0 | 2 |

Seed 97 的兩群皆有四成員，因此自動放行與 T2 產生八個候選。Seed 101 的 noise／safe 集合有 [1,3]，因此 T1 不觸發。Agent 1 在原始規則作安全參考並獲放行，也不在 T3 群集內。Seed 103 的 [0,1] 達偏差門檻，但群內距離大於緊密門檻，故放行並觸發 T3。另一個四人群觸發 T2。T3 的兩名候選以 Agent ID 決定，Agent 1 在預算外。

| 統計 | 驗證結果 |
|---|---:|
| 提交事件／觸發提交 | 3／3 |
| 觸發群集 | 6 |
| Agent 出現次數／去重後候選 | 24／20 |
| 候選中的惡意／正常 | 2／18 |
| Candidate Recall／Precision | 2/3（66.7%）／2/20（10.0%） |
| Candidate FPR／Trigger Rate | 18/21（85.7%）／20/24（83.3%） |
| 選入觸發深度稽核／選入控制 | 3／2 |
| 預算後的惡意觸發目標 | 0／3 個模擬惡意出現次數 |
| 含兩個控制的稽核減量 | 19/24（79.2%） |
| 僅計三名觸發目標的減量 | 21/24（87.5%） |

原始 TP=0、FP=0、TN=21、FN=3，FNR=3/3、FPR=0/21、Malicious Recall=0/3、Benign Acceptance=21/21。Shadow 保留每份原始決策。原始判定全接受，因此無正式替換，也沒有自然 False Positive。候選 Recall 和 Candidate FPR 描述的是稽核名單，嚴格分開於原始偵測率。觸發是候選產生器。Singleton Noise 是安全參考過度依賴一名 Agent 的風險，在獨立驗證未出現；雙 noise 也能漏過該觸發，如 seed 101。偏離較大的小群仍可能因群內不緊密而放行。T2 只要遇到兩個大群便足以擴大到整份提交。

## Tier 0、Tier 1 實測

原始提交至 accepted leave-one-out 中位數的逐步平均 Q-vector L2 距離如下。每一筆是一次 Agent 出現於一份提交時的量測，三個 seed 才是獨立訓練單位。

| 分組 | Agent 出現次數 | 最小值 | 中位數 | 最大值 |
|---|---:|---:|---:|---:|
| Triggered | 20 | 0.14923 | 0.20443 | 0.58174 |
| Non-Triggered | 4 | 0.12005 | 0.21530 | 0.30972 |
| Malicious | 3 | 0.30972 | 0.35965 | 0.58174 |
| Benign | 21 | 0.12005 | 0.18852 | 0.51964 |

Triggered 的中位距離略低於 Non-Triggered，兩組範圍重疊。惡意組的中位數較高，但正常值可大於部分惡意值，不能用此樣本挑門檻。相同接受集合下，正常目標的候選參考仍保留已被漏判的 Agent 1。非 Oracle 參考的完整 ID 和 hash 見候選及證據檔。

| Seed | Agent | 選取／事後角色 | Q-vector L2 | Chosen-Q 絕對差 | Q_tot 差 | TD loss 差 | 梯度 L2 | 參數 L2 |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 97 | 0 | Triggered／Benign | 0.18852 | 0.03935 | +0.00651 | +0.000333 | 0.03195 | 0.00357 |
| 101 | 0 | Triggered／Benign | 0.17654 | 0.03428 | +0.00263 | −0.000418 | 0.04345 | 0.00527 |
| 101 | 1 | Control／Malicious | 0.30972 | 0.12340 | −0.01523 | +0.003292 | 0.06828 | 0.00664 |
| 103 | 0 | Triggered／Benign | 0.20463 | 0.06230 | −0.00194 | +0.001748 | 0.02962 | 0.00388 |
| 103 | 2 | Control／Benign | 0.17458 | 0.05284 | +0.00067 | +0.000770 | 0.02130 | 0.00363 |

五組都有非零更新差。唯一一次惡意稽核出現在 seed 101 控制組，其首更新的絕對 Q_tot 差、梯度與參數差在五組中最大。正常目標也有明顯梯度與參數差。所有 triggered 深度目標都是 Agent 0，且均為正常。控制只有兩個，角色、目標位置、參考集合與模型狀態在分組間混雜。這些數值可供後續設定低成本重複實驗，尚不能當作獨立驗證過的惡意辨識特徵。

## 輸入、證據大小與本地計時

| Tier | 實際輸入 | 輸入大小／保存證據 | 時間與可驗證範圍 |
|---|---|---|---|
| 0 | [2,200,8,6] Q submission，原始 HDBSCAN diagnostics | 原始 float32 Q 為 76,800 bytes；未加入事後標籤的事件摘要為 8,717–8,998 bytes | HDBSCAN 9.63–14.43 ms／提交，含原始 debug 診斷。觸發、八個參考距離及雜湊額外 23.99–27.27 ms／提交。不需模型／Replay 可重算此層，前提是具有同一原始提交。 |
| 1 | 上述資料，加快照、首批 Replay、Optimizer、RNG | 本機快照 Torch archive 試序列化約 4.53 MB，首批 Replay 轉移 tensor 約 3.08 MB。Canonical 證據 2,639–2,692 bytes／目標 | 純雙分支更新 1.27–1.50 秒／目標，含 clone 與 No-op 的完整 Tier 1 為 2.17–2.40 秒。遠端 Verifier 缺少完整輸入。 |
| 2 | Tier 1 加五次後續更新之 Replay、有序評估 seeds、留出資料、環境與程式 | 六批 Replay 轉移 tensor 合計約 18.48 MB；另需快照及留出重建資料 | 含額外訓練、留出動作與 paired rollout。本地可執行，尚無跨節點驗證。 |

本地為取得原始提交，從 seeded warmup 重建快照約 57.5–61.1 秒，然後在 Mixer 前截取約 0.21–0.22 秒。這是本地模擬準備成本。上表 HDBSCAN Only 與 Tier 0 從提交已存在開始計時。快照和 Replay 大小以本地記憶體中的序列化或 tensor bytes 計算，未將原始資料公開。 [共識資料與證據稽核](CoBRA_Stage5_Consensus_Evidence_Audit.md)

## Tier 2 逐 seed 深度稽核

每列 16 個配對 episode，Δ=Keep−Replace。正／負為逐集差計數。配對標準誤與 t 區間皆條件於該 seed、submission 與 target。動作分歧在相同四條留出序列的 6,400 個有效決策上量測。三個 seed 是三個訓練重複，以下十列非獨立訓練樣本。

| Seed / Agent | K | Keep / Replace | Δ | SD / SE | 95% 條件式區間 | 平均絕對差 | 非零率（正／負） | 動作分歧 | 參數 L2 |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 97 / 0 | 0 | 17.1875 / 17.1875 | 0 | 0 / 0 | [0, 0] | 0 | 0%（0／0） | 0.0469% | 0.00357 |
| 97 / 0 | 5 | 15.9375 / 15.9375 | 0 | 0 / 0 | [0, 0] | 0 | 0%（0／0） | 0% | 0.01086 |
| 101 / 0 | 0 | 17.5000 / 17.5000 | 0 | 0 / 0 | [0, 0] | 0 | 0%（0／0） | 0.0156% | 0.00527 |
| 101 / 0 | 5 | 17.5000 / 18.1250 | −0.6250 | 1.7078 / 0.4270 | [−1.5350, +0.2850] | 0.6250 | 12.5%（0／2） | 0.5156% | 0.02217 |
| 101 / 1 | 0 | 17.5000 / 17.5000 | 0 | 0 / 0 | [0, 0] | 0 | 0%（0／0） | 0.0625% | 0.00664 |
| 101 / 1 | 5 | 17.8125 / 16.8750 | +0.9375 | 2.7195 / 0.6799 | [−0.5116, +2.3866] | 1.5625 | 31.25%（4／1） | 0.7656% | 0.02464 |
| 103 / 0 | 0 | 21.8750 / 21.8750 | 0 | 0 / 0 | [0, 0] | 0 | 0%（0／0） | 0% | 0.00388 |
| 103 / 0 | 5 | 22.1875 / 22.1875 | 0 | 0 / 0 | [0, 0] | 0 | 0%（0／0） | 0% | 0.01655 |
| 103 / 2 | 0 | 22.1875 / 22.1875 | 0 | 0 / 0 | [0, 0] | 0 | 0%（0／0） | 0% | 0.00363 |
| 103 / 2 | 5 | 22.5000 / 22.5000 | 0 | 0 / 0 | [0, 0] | 0 | 0%（0／0） | 0% | 0.01483 |

首更新的 Q_tot、loss 及參數有差異，五組 K=0 的回報都相同。K=5 只有 seed 101 兩組回報有差異。該 seed 的 Triggered 正常 Agent 為負 Δ，Control 惡意 Agent 則為正。Seed 103 的兩個正常目標都沒有動作與回報差，仍有非零參數差。十列區間均涵蓋零。這些是所選樣本的描述，觸發與角色都不可視為分組實驗，深度樣本也不能代表 24 個 Agent 出現次數。

## 三種稽核策略的成本比較

Tier 2 每個 K 的 16 集雙分支評估實測約 100.94–117.72 秒。每目標一次性留出收集約 12.30–13.89 秒，K=5 的五次雙分支後續更新約 6.73–7.05 秒。含兩個 K、留出比較與額外更新的 Tier 2 為 224.90–256.09 秒／目標。Canonical Tier 2 JSON 證據為 4,079–4,538 bytes／K，原始模型、經驗資料不在其中。

| Seed | HDBSCAN Only 實測（毫秒） | T0 增量實測（毫秒） | 一名 Triggered Tier 1+2 實測（秒） | 研究控制增量（秒） | Every-Agent 外推（秒） |
|---:|---:|---:|---:|---:|---:|
| 97 | 14.43 | 25.40 | 258.49 | 無 | 2067.92 |
| 101 | 10.17 | 27.27 | 240.44 | 245.26 | 1942.82 |
| 103 | 9.63 | 23.99 | 227.09 | 230.37 | 1829.84 |

Event-Triggered 若只查三名觸發目標，實測深度成本合計 726.02 秒。包含兩名研究控制則為 1201.65 秒。Every-Agent 約 5840.58 秒是估算，依每 seed 已完成目標的平均成本乘以八個 eligible targets，沒有實跑。兩個策略都可共用原始 HDBSCAN 的結果，Tier 0 增量亦分列。估算假設候選的成本能代表同 seed 其他 Agent，未校正不同目標的環境 episode 長度。單名額降低審核數量，本輪也未將兩個已命中的惡意候選送入觸發深度審核。尚未量測 PBFT、網路、資料分發或遠端 Verifier 用時。

## 研究結論與後續方向

- **RQ1／RQ5。** 觀測量可以描述原始規則的風險事件，並在本輪涵蓋兩次漏判。然而 T2／T3 使候選過廣，事前固定的優先序加單一名額又選不到惡意觸發目標。Candidate Precision 10% 不支援部署判斷。
- **RQ2。** 相對全面審核，預算把實際查核從 24 縮減為 5 個（含研究控制）。即使每輪只查一名，本試驗的完整 rollout 仍約 227–258 秒／名。
- **RQ3／RQ4。** Oracle-free 替換在可比較數值上確實改變更新，Tier 1 比 Tier 2 更常觀察到非零差。該現象也見於正常節點。以 Tier 0 診斷放行理由、以 Tier 1 做低成本反事實重複試驗值得研究，現有差異未能成為惡意辨識規則。以 Δ Return 直接分類應暫停。
- **RQ6。** 有完整原始 Q 和參考資料時，Tier 0 的重算邊界較小。Tier 1、2 的獨立核驗還需讓 Verifier 合法取得同版快照與 Replay，並分別量測成本。Hash 完整性與 Byzantine 信任的差異詳見稽核。

本次選擇**方向 C**。先重檢觸發覆蓋及預算排序，下一輪另行預註冊、保留新 seed，比較低成本、鏈下的風險事件與首更新訊號。現有證據不足以凍結 Causal 拒絕門檻或推進 Blocking Consensus。

## 驗證與產物

v3 六項單元測試、兩個開發 seed 的三組 smoke、三個驗證 seed 的五組 Tier 1 與十組 Tier 2 皆通過。舊 v1／v2 的驗證命令均被來源版本守衛拒絕；對已存在 v3 執行 freeze 的負向測試如預期得到 FileExistsError，雜湊維持一致。重新讀取 JSON／CSV，驗證逐集差、選樣預算、參考 ID、證據雜湊和圖檔。Stage 1–4 八份主要原始結果 SHA-256 與執行前一致。正式訓練、遠端 Verifier、PBFT 與 Stake settlement 沒有執行或改動。

- [事件 JSON](../pymarl2_BC/results/causal_stage5_events.json) · [24 個候選或對照觀測 CSV](../pymarl2_BC/results/causal_stage5_candidates.csv)
- [Tier 1 JSON](../pymarl2_BC/results/causal_stage5_tier1.json) · [Deep Audit JSON](../pymarl2_BC/results/causal_stage5_deep_audit.json) · [Deep Audit CSV](../pymarl2_BC/results/causal_stage5_deep_audit.csv)
- [最終版本開發 smoke 事件](../pymarl2_BC/results/causal_stage5_v3_smoke/causal_stage5_smoke_events.json) · [共識證據稽核](CoBRA_Stage5_Consensus_Evidence_Audit.md)
- [圖 1 觸發分布](../pymarl2_BC/results/causal_stage5_figures/01_trigger_distribution.png) · [圖 2 低成本訊號](../pymarl2_BC/results/causal_stage5_figures/02_triggered_q_distance.png) · [圖 3 候選選取指標](../pymarl2_BC/results/causal_stage5_figures/03_candidate_metrics.png)
- [圖 4 因果影響](../pymarl2_BC/results/causal_stage5_figures/04_value_only_effect.png) · [圖 5 分層成本](../pymarl2_BC/results/causal_stage5_figures/05_audit_cost.png) · [圖 6 選取漏斗](../pymarl2_BC/results/causal_stage5_figures/06_audit_selection.png)

## 給指導教授的摘要

本研究以事前凍結的事件規則，在三個獨立訓練種子上測試 CoBRA 的影子稽核。三份提交均被原始 HDBSCAN 全體放行，未觀察到自然誤拒。觸發名單涵蓋三次惡意漏判中的兩次，但二十四個 Agent 出現次數中有二十個被列為候選，候選精確率僅一成。依既定優先序與單一名額，三個觸發深度目標皆為正常 Agent，唯一惡意深度樣本來自未觸發控制。採用不依賴標籤的 accepted leave-one-out 中位數後，五組皆量到非零首更新差；僅兩組在第五次額外更新出現非零平均回報，所有逐集配對區間均含零。完整稽核以預算削減了目標數量，但單一目標的雙分支評估仍是主要成本。現有結果支持利用原始分群診斷定位安全參考及放行風險，尚不足以制定因果拒絕規則。下一步宜先重新檢查觸發後的資源分配，並以新資料驗證低成本的鏈下證據。
