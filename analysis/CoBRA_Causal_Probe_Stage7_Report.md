# CoBRA Stage 7 跨 Seed 與跨 Agent 排序泛化 Pilot

## 研究問題與版本

Stage 6 的 Q-value Distance Ranking（B）在固定 Agent 1 的三份提交中命中 3/3，原始 Trigger Priority Ranking（A）命中 2/3。Stage 7 在固定 Top-1 預算下比較兩種排序，並分開量測 Candidate Coverage 和排序命中。原始開發基準為 `f0d4a0dfcfb6c1957e331426e3a3fc7697084d9f`。遠端 Stage 6 為 `a38209d421921aa8d3a9fb3b117aab770fc50672`，Stage 7 程式提交為 `c35686ee19e268d89c6f738b191dbb7113d8951a`。Protocol SHA-256 為 `99a0edcdb00f7617c8d814c864f0dfc03612fecbee596874b5adbe315eb32783`。

## 設計與程式稽核

Windows CPU 單執行緒，固定 Stag Hunt、8 Agents、6 Actions、每集上限 200、QMIX、warmup 40 次、Replay Episodes 8、Batch Size 2。每個 Seed 指定一名惡意 Agent。Advanced Attack 沿用 sgn、半徑倍率 1.5、關閉噪聲。每個 Seed 以相同訓練快照、Replay、提交與 HDBSCAN 診斷執行 A／B 比較。一份提交的 Q Tensor 形狀為 `[2, 200, 8, 6]`，各軸是 Batch、Time、Agent、Action。

- `NQLearner.train()` 以 `_attack_agent_ids()` 解析單一身份，`prepare()` 把非空的 `causal_probe_traitor_id` 傳至離線 Learner。Online 一律返回 `[1]`，Offline 省略時也返回 `[1]`。Warmup 仍走原 `attack_mode = "none"` 分支，Advanced Attack 數值路徑沿用現有程式。
- `top1_plan()` 重用 Stage 6 的 `plan_event()`。A 按 T1、T3、T2 與 Agent ID 排序。B 使用提交到 accepted leave-one-out median 的平均 Q-vector L2 降序，精確同值時按 Agent ID。兩組均使用同一批具有有效參考與有限距離的候選。
- `run()` 在工作清單寫入 JSON／CSV 後才讀取實際的 `attack_stats["traitor_ids"]` 並核對協定身份。Tier 1 只執行 A／B Top-1 聯集，每個目標一次，以 Stage 5 `first_update()` 利用相同 Snapshot、Replay、RNG、Optimizer、Target Network 與首次 TD Target 做 Value-only K=0。Shadow 結果僅供分析。

## 正確性驗證

前五階段相關單元測試加 Stage 7 新測試合計 27 項通過。Smoke Test 使用歷史 Seed 107／Agent 1，以及開發 Seed 67／Agent 0、Seed 79／Agent 7。三組均通過身份、非目標切片及入選目標首次更新檢查。Seed 107 同時比對已發布 Stage 6 事件與修改前本機重跑，提交 Hash、HDBSCAN Labels／Accepted／Rejected／診斷、A／B、λ 統計、半徑、Replay Hash、Optimizer Hash 及首次更新指標相同。移除快照設定中的新身份欄位後，快照 Hash 相同。Online 相容性涵蓋身份選擇單元測試，端到端鏈上路徑未執行。

## 重現方式

需具有凍結協定所載版本的本機 Bridge 和原始 HDBSCAN 來源。第三方檔案仍留本機。使用程式提交 `c35686e` 與獨立輸出目錄。Smoke 的 `check.json` 來自 Stage 6 checkout 的 Seed 107 重跑，使用 `scan()`、`plan_event()` 和 A Top-1 的 `run_tier1()`，保存 event、plan、attack_stats 與 audits。

```powershell
$env:PYTHONPATH = 'pymarl2_BC/src'
$env:MPLCONFIGDIR = 'local-runs/stage7-mpl-cache'
$py = '.\.causal-venv\Scripts\python.exe'
& $py -m unittest test_causal_intervention test_causal_stage3 test_causal_stage4 test_causal_stage5 test_causal_stage6 test_causal_stage7
& $py pymarl2_BC/src/run_causal_stage7.py smoke --baseline local-runs/stage7-baseline-20261124/check.json --output-dir local-runs/stage7-smoke-final-20261124
& $py pymarl2_BC/src/run_causal_stage7.py freeze --output-dir local-runs/stage7-freeze-20261124
& $py pymarl2_BC/src/run_causal_stage7.py pilot --protocol local-runs/stage7-freeze-20261124/causal_stage7_protocol.json --output-dir local-runs/stage7-ranking-generalization-20261124
& $py pymarl2_BC/src/plot_causal_stage7.py local-runs/stage7-ranking-generalization-20261124
```

重跑需為每個寫入命令選用全新的路徑。Pilot 會比對執行環境、Git commit、來源及歷史資料 SHA-256。

## 逐 Seed 實測

全部 16 個 Seed 完成，每個 Agent ID 分配兩次。沒有空候選集、無效參考、非有限排序距離、全零 λ 或執行失敗。本表的 λ 欄為 400 個有效 Batch–Time 元素中 λ 大於 0 的數量。

| Seed | 惡意 ID | 合格候選數 | 惡意合格 | A 選擇 | B 選擇 | A 命中 | B 命中 | λ > 0 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 127 | 0 | 8 | 1 | 2 | 0 | 0 | 1 | 337 |
| 131 | 1 | 6 | 0 | 0 | 3 | 0 | 0 | 394 |
| 137 | 2 | 8 | 1 | 0 | 2 | 0 | 1 | 388 |
| 139 | 3 | 6 | 1 | 0 | 3 | 0 | 1 | 365 |
| 149 | 4 | 3 | 0 | 0 | 5 | 0 | 0 | 383 |
| 151 | 5 | 5 | 0 | 0 | 3 | 0 | 0 | 399 |
| 157 | 6 | 8 | 1 | 3 | 6 | 0 | 1 | 342 |
| 163 | 7 | 8 | 1 | 0 | 7 | 0 | 1 | 380 |
| 167 | 0 | 8 | 1 | 4 | 0 | 0 | 1 | 328 |
| 173 | 1 | 4 | 0 | 0 | 5 | 0 | 0 | 391 |
| 179 | 2 | 8 | 1 | 5 | 2 | 0 | 1 | 378 |
| 181 | 3 | 8 | 1 | 4 | 7 | 0 | 0 | 360 |
| 191 | 4 | 6 | 1 | 3 | 4 | 0 | 1 | 388 |
| 193 | 5 | 8 | 1 | 0 | 5 | 0 | 1 | 380 |
| 197 | 6 | 6 | 1 | 0 | 6 | 0 | 1 | 400 |
| 199 | 7 | 5 | 0 | 2 | 6 | 0 | 0 | 347 |

## 配對統計與覆蓋

| 分析集 | Seed 數 | A Top-1 | B Top-1 | B−A | 均勻隨機期望命中 | 候選可達上限 |
|---|---:|---:|---:|---:|---:|---:|
| 全部 | 16 | 0/16 | 10/16 | +62.5 個百分點 | 1.5/16 | 11/16 |
| HDBSCAN 漏判 | 16 | 0/16 | 10/16 | +62.5 個百分點 | 1.5/16 | 11/16 |
| 惡意身份在 Eligible Set | 11 | 0/11 | 10/11 | +90.9 個百分點 | 1.5/11 | 11/11 |

全部 Seed 的 paired counts 為兩者命中 0、僅 A 命中 0、僅 B 命中 10、兩者均未命中 6。Seed-level 配對差樣本標準差為 0.50。每個策略各稽核 16 個目標，Top-1 Precision 分別是 0/16 和 10/16。正常稽核負擔分別為 16/112 和 6/112。相較各自稽核 128 個有參考的目標，每種 Top-1 策略的目標數均減少 87.5%。隨機期望依每份提交的惡意合格數除以合格總數，再跨 Seed 加總。候選可達上限只計算集合內存在惡意目標的 Seed。

原始 HDBSCAN 的 TP／FP／TN／FN 為 **0／2／110／16**。兩個自然 FP 皆出現在 Seed 173，為 Agent 2 和 3。Candidate Recall 與 Eligible Candidate Recall 均為 11/16（68.75%），Candidate Precision 為 11/105（10.48%），正常 Agent 的候選納入率為 94/112（83.93%），整體候選率為 105/128（82.03%）。

| 惡意 Agent ID | 惡意候選覆蓋 | A 命中 | B 命中 |
|---:|---:|---:|---:|
| 0 | 2/2 | 0/2 | 2/2 |
| 1 | 0/2 | 0/2 | 0/2 |
| 2 | 2/2 | 0/2 | 2/2 |
| 3 | 2/2 | 0/2 | 1/2 |
| 4 | 1/2 | 0/2 | 1/2 |
| 5 | 1/2 | 0/2 | 1/2 |
| 6 | 2/2 | 0/2 | 2/2 |
| 7 | 1/2 | 0/2 | 1/2 |

## 研究問題判讀

1. **Q1、Q5。** B 的優勢重現，而且十個改善皆來自同一份提交上的配對比較。配對結果以 Seed 為單位。八種身份各只有兩個 Seed，因此身份別結果只作描述。
2. **Q2、Q3。** B 在七種非 Agent 1 身份上皆至少命中一次。新 Agent 1 的兩份提交裡，兩個惡意目標均是多成員 Noise Set 的一員，未符合 singleton 觸發條件。由於每個 Seed 只測一種身份，本實驗無法把覆蓋差異單獨歸因於 Agent ID。
3. **Q4。** B 的六次未命中有五次在候選生成階段即失去機會。Seed 131、173 是多成員 Noise Set。Seed 149、199 的惡意目標位於安全參考群。Seed 151 的目標群既不緊密也未超過偏離門檻。唯一有合格惡意目標卻排錯的是 Seed 181，正常 Agent 7 距離 0.20131，高於惡意 Agent 3 的 0.18778。
4. **Q6。** A 和 B 的正式研究比較均使用 Top-1。共享 HDBSCAN 平均每 Seed 2.85 ms，參考與觸發 6.70 ms，聯合排序 0.089 ms。程式未分別獨立計時 A 與 B 的排序。Tier 1 聯集共 32 個唯一目標，實測合計 15.91 s，平均每 Seed 0.995 s。按目標計時重新分攤給 A、B 的總量分別為 7.78 s、7.90 s。分攤值是共用執行的估算，差距也受所選目標與計時變異影響。含 warmup 和擷取的掃描實測共 165.70 s。這些都屬本地 CPU 成本。
5. **Q7。** 32 個 Value-only K=0 更新全部通過首次 TD Target、No-op、RNG、Snapshot、Replay、參考值與非目標切片檢查。當中 10 個是惡意目標、22 個是正常目標。惡意與正常的 Gradient L2 分別為 0.05142–0.20558 與 0.00673–0.06451，範圍重疊。Parameter L2 分別為 0.00840–0.01879 與 0.000845–0.007529，在本批入選樣本有間隔。兩組 Q_tot 與 TD Loss 均有正負值。樣本本身經排序挑選，參數差間隔可能反映選取機制，仍需事前固定的獨立比較。
6. **Q8、Q9。** 結果支持在固定候選與 Top-1 預算下使用 B 作為稽核排序候選。正式 HDBSCAN 的漏判仍為 16/16。沒有 Tier 2、長期回報、端到端共識或跨攻擊型態的證據。Stage 8 優先研究不依賴 Ground Truth 的 Candidate Generation，保留 B 作排序基準，再測 Tier 1 對已知距離及候選特徵的增量資訊。

## 產物與完整性

原始目錄為 `local-runs/stage7-ranking-generalization-20261124/`。發布目錄包含 [協定](../pymarl2_BC/results/stage7/causal_stage7_protocol.json)、[提交事件](../pymarl2_BC/results/stage7/causal_stage7_submission_events.json)、[候選排序 CSV](../pymarl2_BC/results/stage7/causal_stage7_candidate_ranking.csv)、[策略比較 CSV](../pymarl2_BC/results/stage7/causal_stage7_strategy_comparison.csv)、[Tier 1 證據](../pymarl2_BC/results/stage7/causal_stage7_tier1_evidence.json)、[統計摘要](../pymarl2_BC/results/stage7/causal_stage7_summary.json)及 [Manifest](../pymarl2_BC/results/stage7/causal_stage7_data_manifest.json)。已驗證 16 個提交、128 列候選資料、32 列策略配對、32 筆 Tier 1 Evidence Hash，以及全部發布副本的逐位元組一致性。

圖表包含 [Top-1 命中](../pymarl2_BC/results/stage7/figures/causal_stage7_01_hits.png)、[逐 Seed 配對](../pymarl2_BC/results/stage7/figures/causal_stage7_02_seed_matrix.png)、[身份別結果](../pymarl2_BC/results/stage7/figures/causal_stage7_03_agent_generalization.png)、[覆蓋與命中](../pymarl2_BC/results/stage7/figures/causal_stage7_04_coverage.png)及 [實測與分攤成本](../pymarl2_BC/results/stage7/figures/causal_stage7_05_cost.png)。

## 給指導教授的研究摘要

本研究檢驗 CoBRA Stage 6 的 Q-value 距離排序能否在更換訓練 Seed 和惡意 Agent 身份後維持 Top-1 稽核優勢。Stage 7 事前固定 16 個新 Seed，將八種身份各配置兩次，沿用 Stag Hunt、QMIX 與原始 Advanced Attack。在每份相同提交與合格候選上，依觸發優先級排序的 A 命中 0/16，以 Q-value 距離排序的 B 命中 10/16，配對差為 62.5 個百分點；均勻隨機期望為 1.5/16。原始 HDBSCAN 漏判全部 16 個惡意提交，候選只涵蓋 11 個。B 在涵蓋時命中 10/11，六次未命中有五次源於候選缺席。兩個新 Agent 1 皆因多成員 Noise Set 未被納入，B 則在其餘七種身份均有命中。32 次唯一的首次更新共耗 15.91 秒並通過正確性檢查，入選樣本中的部分更新指標仍有重疊。本次只支持離線稽核排序的初步泛化，各身份僅兩個 Seed，尚無長期回報或正式防禦成效證據。建議 Stage 8 優先改善候選覆蓋，保留 B 作固定排序基準，再用獨立資料檢驗 Tier 1 的額外辨識價值。
