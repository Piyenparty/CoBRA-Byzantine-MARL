# CoBRA Stage 6 候選排序與稽核預算 Pilot

## 研究問題與來源

在 Stage 5 原始候選集與相同可用參考條件下，比較原始優先序、Tier 0 Q-value 距離排序及固定隨機排序。主要假設是距離排序可在相同預算選中更多模擬惡意 Agent。另比較預算由 1 至 2 的額外命中與成本，以及入選樣本的 Tier 1 首更新差異。Stage 1–5 提供受控干預、參考規則與放行風險資料；Stage 6 研究如何配置稽核名額。

指定 Base、開始 HEAD 與執行 HEAD 都為 f0d4a0dfcfb6c1957e331426e3a3fc7697084d9f，local origin/main 指標與其一致。研究分支為 research/stage6-shadow-ranking。開始時 AGENTS.md 已有未提交修改，biscotti/ 與 bc_bridge.py 已是未追蹤檔案，均保留在本機。Stage 5 凍結來源清單與本機逐檔 SHA-256 比對相同，包括目前本機提供的原始 HDBSCAN 和 Bridge。新程式是此 HEAD 上的工作區增量，以凍結協定裡的檔案雜湊識別。未 Commit、Push 或 Merge。 [Stage 5 結果](CoBRA_Causal_Probe_Stage5_Report.md) · [共識證據稽核](CoBRA_Stage5_Consensus_Evidence_Audit.md)

## 設定、策略與資料隔離

CPU、單執行緒、Stag Hunt、8 Agents、6 Actions、episode limit 200、QMIX、warmup 40、Replay Episodes 8、Batch Size 2。原 Advanced Attack 使用 Agent 1、sgn、無 noise injection、半徑 1.5。每 seed 只有一份 submission。使用 Stage 5 的 SubmissionCapture、原始 HDBSCAN、reference_median 與 first_update。Stage 6 舊結果重現只讀 seeds 97、101、103 保存的診斷；Seed 67 只作新 smoke。獨立 Pilot 固定 seeds 107、109、113。未執行任何 Tier 2 rollout。

| 策略 | 排序方式 |
|---|---|
| A | 原 Stage 5 T1 → T3 → T2 → Agent ID，然後限制到三策略共用的 eligible set。 |
| B | 依提交和 accepted leave-one-out 中位數之平均 Q-vector L2，由大到小，完全相等才按 Agent ID。 |
| C | 由固定 salt、training seed 和 submission SHA-256 產生 Python Random 的整數種子。對升序 eligible IDs 用 MT19937 shuffle，使用獨立 RNG。 |

Candidate generation 仍由 Stage 5 triggers 決定。共同 Eligible Set 排除 reference_unavailable 與缺少或非有限的距離，不用 Oracle 剔除參考成員。另保存 Stage 5 原始 Top-1 和可實際執行的原始 Top-1，避免將統一 eligibility 的影響混入基準。Top-1 與 Top-2 永遠是同一排序的前綴。

排序輸入投影為 HDBSCAN 診斷、accepted IDs、提交識別和 Agent 的可用性／距離三元組。提交事件與排名 CSV 先保存，之後才執行 Top-2 聯集的 Tier 1；每個唯一目標只做一次。Ground Truth 只在 manifest 與工作清單落盤後作研究評估。所有首更新維持 Shadow Mode，保存 Replay、快照及證據 hash，並檢查相同 TD targets、RNG、No-op 和原始 Snapshot／Optimizer 不變。

### 指標和分母

- Candidate Recall 為候選惡意數／全部惡意出現次數，Precision 為候選惡意數／全部候選，Candidate FPR 為候選正常數／全部正常出現次數，Trigger Rate 為候選數／全部 Agent 出現次數。種子是主要獨立單位。
- Audited Malicious Recall 為選中惡意數／全部惡意，Precision@k 為選中惡意數／實際選中數，Benign Audit Burden 為選中正常數／全部正常。Audit Reduction 為 1−選中數／同事件全部具有參考值的 Agent 數。
- 共同 eligible 候選數 n、其中惡意數 m、實際選擇數 k 時，均勻抽選的期望命中個數為 k×m/n，至少一個命中機率為 1−C(n−m,k)/C(n,k)。Oracle 上限只計 min(m,k)。本輪每份提交只有一名惡意，期望命中數與命中機率相同。n=0 的逐事件隨機機率標示 N/A；跨 seed 的每份提交期望命中率將無可抽事件視作無命中。
- 指標分母為零保存 null。跨 seed 報告樣本標準差，不以 Agent、策略、Budget 或指標列作獨立試驗。成本分別記錄每個唯一目標的實際時間，單獨執行某策略的成本以其已量測目標加總，仍是分配推估。

## 實作

- [causal_stage6.py](../pymarl2_BC/src/causal_stage6.py) 的 observable_plan 實作順序、eligibility、固定亂數與排名前綴；evaluate_ranking、candidate_counts、generation_metrics、ranking_metrics、summarize_comparisons 處理事後標籤、理論基準及跨 seed 統計；audit_unique 將相同目標共用。
- [run_causal_stage6.py](../pymarl2_BC/src/run_causal_stage6.py) 的 provenance／protocol 凍結來源與歷史結果、plan_event／ranking_rows 寫觀測清單、run_tier1／run 呼叫原始 Stage 5 稽核、main 拒絕覆寫並支援 smoke、freeze、pilot。
- [test_causal_stage6.py](../pymarl2_BC/src/test_causal_stage6.py) 驗證舊排序、Ground Truth／RNG 隔離、Q 距離優先、無效值、前綴與唯一路徑、理論期望及雜湊／防覆寫。
- [plot_causal_stage6.py](../pymarl2_BC/src/plot_causal_stage6.py) 的 draw 由產物繪出每個 seed 的兩種預算命中、Tier 1 分配成本和首更新訊號。

## 逐 seed 原始判定與選擇結果

三個 seed 的原始 HDBSCAN 都接受八名 Agent，拒絕列表皆空。候選中沒有不可用參考或非有限距離。完整 labels、scores、原因及各策略完整排序可讀取事件 JSON 和排名 CSV。

| Seed | 原始 Noise | Stage 5 候選，保留原排名 | A Top-1／Top-2 | B Top-1／Top-2 | C Top-1／Top-2 |
|---:|---|---|---|---|---|
| 107 | [] | [1,7,2,3,4,6] | [1]／[1,7] | [1]／[1,4] | [6]／[6,1] |
| 109 | [3,5] | [1,2,0,4,6,7] | [1]／[1,2] | [1]／[1,6] | [0]／[0,1] |
| 113 | [5] | [5,3,6,7,0,1,2,4] | [5]／[5,3] | [1]／[1,4] | [3]／[3,0] |

Seed 107、109 的 Agent 1 均與另一成員形成 T3 群集，A 和 B 都排第一。Seed 113 的原始安全 noise 是正常 Agent 5。T1 令 A 排 Agent 5 第一，其次是 T3 的 Agent 3；惡意 Agent 1 因四人群自動放行而進入 T2 候選，在 A 排第六，依 B 排第一。Stage 5 完全原始 Top-1 另存為 [1]、[1]、[5]，此批與共用 eligibility 的 A 相同。未調整原始候選或判定。

原始防禦 TP=0、FP=0、TN=21、FN=3。固定候選集合涵蓋惡意 3/3，候選 Precision=3/20（15.0%）、Candidate FPR=17/21（81.0%）、Trigger Rate=20/24（83.3%），其 eligible 數量是 20。Stage 5 舊批候選 Recall=2/3，此處不同的是提交和 seed。排序沒有改變本批的 Candidate Recall。Oracle 上限在兩個 budget 都是 3/3，因為三名惡意皆已在共同集合內。

## Pooled 比較與跨 seed 波動

| 策略 | Budget | 惡意／正常選中 | Audited Recall | Precision@k | Benign Audit Burden | Audit Reduction | Recall 跨 seed 平均 ± 樣本 SD |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 1 | 2／1 | 2/3 | 2/3 | 1/21 | 87.5% | 66.7% ± 57.7 個百分點 |
| A | 2 | 2／4 | 2/3 | 2/6 | 4/21 | 75.0% | 66.7% ± 57.7 個百分點 |
| B | 1 | 3／0 | 3/3 | 3/3 | 0/21 | 87.5% | 100% ± 0 個百分點 |
| B | 2 | 3／3 | 3/3 | 3/6 | 3/21 | 75.0% | 100% ± 0 個百分點 |
| C | 1 | 0／3 | 0/3 | 0/3 | 3/21 | 87.5% | 0% ± 0 個百分點 |
| C | 2 | 2／4 | 2/3 | 2/6 | 4/21 | 75.0% | 66.7% ± 57.7 個百分點 |

均勻抽選 Top-1 的逐 seed 命中期望是 1/6、1/6、1/8，平均 15.28%；Top-2 是 2/6、2/6、2/8，平均 30.56%。相當於三輪預期命中 0.4583／0.9167 次。C 實測 0／2 命中是凍結亂數的一次結果。B 在兩個預算皆超過 C 實測與理論期望，且達本批 Oracle 上限。A、B 的差異實際只來自 seed 113，另外兩個 seed 打平。跨 seed 的 Precision 樣本 SD 在 A1／A2 分別為 57.7／28.9 個百分點，B1／B2 均為 0，C1／C2 為 0／28.9。樣本 SD 為 0 只代表本批三個觀測相同，無法推論未來穩定性或統計顯著。

## Tier 1 的 13 個唯一目標

差值符號是 Keep−Replace，chosen-Q 欄為有效位置絕對差均值。所有目標使用 Stage 5 原有的 Value-only 同快照／同 Replay／同 TD targets 配對。這些結果描述首次更新。

| Seed | Agent | 事後標籤 | Chosen-Q | Q_tot 差 | TD loss 差 | 梯度 L2 | 參數 L2 |
|---:|---:|---|---:|---:|---:|---:|---:|
| 107 | 1 | 惡意 | 0.23738 | −0.02743 | −0.006275 | 0.18443 | 0.01579 |
| 107 | 4 | 正常 | 0.15566 | −0.00513 | −0.005476 | 0.06867 | 0.00787 |
| 107 | 6 | 正常 | 0.12046 | +0.00881 | +0.000927 | 0.04608 | 0.00509 |
| 107 | 7 | 正常 | 0.12668 | −0.01734 | −0.006263 | 0.13909 | 0.01210 |
| 109 | 0 | 正常 | 0.02479 | +0.00287 | −0.000401 | 0.02235 | 0.00413 |
| 109 | 1 | 惡意 | 0.14139 | −0.00348 | +0.000976 | 0.01483 | 0.00419 |
| 109 | 2 | 正常 | 0.00940 | +0.00167 | −0.000498 | 0.01878 | 0.00289 |
| 109 | 6 | 正常 | 0.03504 | +0.00194 | −0.000198 | 0.00694 | 0.00130 |
| 113 | 0 | 正常 | 0.05745 | −0.00439 | −0.000811 | 0.02700 | 0.00401 |
| 113 | 1 | 惡意 | 0.18172 | −0.03591 | −0.003466 | 0.20009 | 0.01600 |
| 113 | 3 | 正常 | 0.05139 | +0.00805 | −0.000268 | 0.02507 | 0.00261 |
| 113 | 4 | 正常 | 0.07936 | −0.00860 | −0.000631 | 0.05036 | 0.00623 |
| 113 | 5 | 正常 | 0.02586 | −0.000008 | −0.002230 | 0.02283 | 0.00386 |

惡意 3 個、正常 10 個入選。Agent 1 的 Q_tot 差三次為負，部分正常也為負。Seed 109 惡意樣本的梯度差 0.01483 低於兩個正常目標；其參數差 0.00419 小於 seed 107 正常 Agent 7 的 0.01210。Q_tot、loss、梯度、參數的觀測範圍均有重疊。這是由排序挑選的樣本，數值受 seed、參考值與目標身份影響，不能用作分類準確率或回報改善。Stage 1–4 的更新機制診斷與 Stage 5 候選診斷仍成立；本輪只新增排序比較。

## 成本與下一步

| Seed | HDBSCAN 實測 ms | Tier 0 排名實測 ms | 唯一 Tier 1 目標 | 聯集 Tier 1 實測秒 | 端點本機計算秒，含 warmup |
|---:|---:|---:|---:|---:|---:|
| 107 | 12.69 | 0.125 | 4 | 1.573 | 11.608 |
| 109 | 3.02 | 0.124 | 4 | 1.493 | 10.381 |
| 113 | 2.14 | 0.116 | 5 | 1.881 | 10.405 |

排序時間含第二次重算作確定性檢查；本機計算總時間為 scan 與 Tier 1 階段相加，不含另一次輸出 IO。13 個唯一目標實測合計 Tier 1 約 4.947 秒，每目標含正確性檢驗約 0.367–0.432 秒。策略單獨執行的分配推估見下表，取該策略選中目標的實測時間加總後，以三個 seed 計平均與樣本 SD。

| 策略 | Top-1 平均 ± SD（秒） | Top-2 平均 ± SD（秒） | 額外命中／三個 seed |
|---|---:|---:|---:|
| A | 0.374 ± 0.005 | 0.764 ± 0.035 | 0 |
| B | 0.370 ± 0.002 | 0.740 ± 0.003 | 0 |
| C | 0.372 ± 0.009 | 0.743 ± 0.010 | +2，僅這次固定 shuffle |

**值得增加獨立 seed 驗證，優先保留 B Top-1。** 本批候選覆蓋已達 3/3，A 的瓶頸是排序；Stage 5 舊批曾有候選漏掉惡意，跨批仍需獨立監測 Coverage。B 相比 A 多命中一次，無需增大預算；B Top-2 約增加 0.370 秒／seed 且只增加正常稽核。若再做研究，應預先固定 B，擴大獨立種子並平衡或輪替惡意 Agent 位置，檢驗排名是否超過隨機且不依賴固定身份。現有 Tier 1 指標可保留做輔助描述，尚無證據推進拒絕門檻或正式共識。此任務未啟動 Stage 7。

## 驗證、版本與重跑

七項新增測試與 16 項既有因果單元測試均通過。Seed 67 smoke 的 labels、accepted/rejected、安全參考與 Stage 4 保存結果相同，五個唯一 Tier 1 目標通過檢查。另對正式非同步 episode 201 比較 Keep、惡意目標 detach Keep 與正式路徑，四個模型、Adam 和 target refresh 全部一致。正式同步共識、完整訓練及 Tier 2 未執行。Protocol 的 26 份來源、26 份歷史產物及 13 筆證據已重新核對。歷史 Stage 5 protocol SHA-256 仍是 9323427590b43d828aafba8df894a078d60f2fe5da81ce72340e11be7d68fe4c。

最終 Stage 6 protocol SHA-256 為 d836b8960cf8e61e990a76c6d3cfa216d9e36b8998d25890c3c0d115e778c368。

```powershell
git status --short --branch
git rev-parse HEAD
git switch -c research/stage6-shadow-ranking
$env:MPLCONFIGDIR = Join-Path (Get-Location) '.causal-venv/matplotlib-cache'
.\.causal-venv\Scripts\python.exe -m unittest discover -s pymarl2_BC/src -p 'test_causal*.py'
$env:PYTHONPATH = 'pymarl2_BC/src'
.\.causal-venv\Scripts\python.exe -m unittest test_causal_intervention test_causal_stage3 test_causal_stage4 test_causal_stage5 test_causal_stage6
.\.causal-venv\Scripts\python.exe pymarl2_BC/src/run_causal_stage6.py smoke --output-dir local-runs/stage6-smoke-20261122
$stage6Run = 'local-runs/stage6-pilot-20261122'
.\.causal-venv\Scripts\python.exe pymarl2_BC/src/run_causal_stage6.py freeze --output-dir $stage6Run
.\.causal-venv\Scripts\python.exe pymarl2_BC/src/run_causal_stage6.py pilot --protocol "$stage6Run/causal_stage6_protocol.json" --output-dir $stage6Run
.\.causal-venv\Scripts\python.exe pymarl2_BC/src/plot_causal_stage6.py --input-dir $stage6Run --output-dir "$stage6Run/figures"
```

首次切分支因沙箱限制無法寫入 .git，經授權用同指令完成。GitHub 頁面未能取得，本報告的 version 依本地 Git 與來源 SHA-256。重跑用新的輸出目錄，並指向相符來源的凍結協定。測試探索的 discovery 路徑另外產生既有 DeprecationWarning，明確指定五個測試 module 時，23 個測試均正常執行。

## 實驗產物

Git 可取得的 Pilot 摘要包含 [凍結協定](../pymarl2_BC/results/stage6/causal_stage6_protocol.json)、[Summary JSON](../pymarl2_BC/results/stage6/causal_stage6_summary.json)、[策略比較 CSV](../pymarl2_BC/results/stage6/causal_stage6_strategy_comparison.csv)、[逐 seed 命中圖](../pymarl2_BC/results/stage6/figures/causal_stage6_hits.png) 和 [成本與 Tier 1 圖](../pymarl2_BC/results/stage6/figures/causal_stage6_cost_effect.png)。以下 local-runs 連結指向本機完整產物。

Git 發布目錄也提供 [Submission Events](../pymarl2_BC/results/stage6/causal_stage6_submission_events.json)、[Candidate Ranking CSV](../pymarl2_BC/results/stage6/causal_stage6_candidate_ranking.csv)、[Tier 1 Evidence JSON](../pymarl2_BC/results/stage6/causal_stage6_tier1_evidence.json) 和 [資料 Manifest](../pymarl2_BC/results/stage6/causal_stage6_manifest.json)。

- [Frozen Protocol](../local-runs/stage6-pilot-20261122/causal_stage6_protocol.json) · [Submission Events](../local-runs/stage6-pilot-20261122/causal_stage6_submission_events.json)
- [Candidate Ranking CSV](../local-runs/stage6-pilot-20261122/causal_stage6_candidate_ranking.csv) · [Strategy Comparison CSV](../local-runs/stage6-pilot-20261122/causal_stage6_strategy_comparison.csv)
- [Tier 1 Evidence JSON](../local-runs/stage6-pilot-20261122/causal_stage6_tier1_evidence.json) · [Summary JSON](../local-runs/stage6-pilot-20261122/causal_stage6_summary.json)
- [逐 seed 命中圖](../local-runs/stage6-pilot-20261122/figures/causal_stage6_hits.png) · [成本與 Tier 1 圖](../local-runs/stage6-pilot-20261122/figures/causal_stage6_cost_effect.png) · [Smoke 事件](../local-runs/stage6-smoke-20261122/causal_stage6_submission_events.json)
