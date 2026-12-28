# CoBRA 研究方向重整｜2026-12-28

**狀態：研究設計及討論稿（尚未實作或完成驗證）**  
**用途：供學姊、指導教授及 AI 研究助理理解本週新增的研究主軸，非程式實作指令或實驗成果。**

本文件整理自 2026-12-28 的「研究方向重整」及同步講稿；以這份文件的三項研究方向為準。既有程式、凍結協定與歷史實驗完整保留。分支由 GitHub `main` 的 `f0d4a0dfcfb6c1957e331426e3a3fc7697084d9f` 建立，僅新增本文；其他 Stage 8 實驗分支沒有合併進來。

## 1. 研究摘要與動機

在學姊既有 CoBRA（Consensus-Embedded Byzantine-Robust Aggregation）架構之上，規劃導入 Causal Intervention，利用相同學習起點下保留原始 Q-value（Keep）與使用可信參考值替換（Replace）的受控比較，評估原有防禦的處置是否合理。

CoBRA 原有 HDBSCAN、餘弦相似度、群集大小、緊密度及偏移程度反映提交的幾何／統計關係；但統計異常程度不等於實際學習傷害。希望研究原有方法可能忽略的兩個情況：

- **統計偏離較高但保留原值反而有利：** 原有修復可能破壞有價值的資訊。
- **統計偏離較低但替換反而有利：** 原有接受判定可能忽略學習傷害。

因此，研究重點由單向補判轉向**學習效益導向的雙向處置評估**，並保留情境依賴與群體聯合干預。若證據具有增量價值，後續再由委員獨立重驗，降低對單一 Miner 的信任依賴。

這不是假定所有偏離較大的提交都是惡意，也不是假定所有 Keep 較好的提交都是正常。目標是先理解相對學習影響，再驗證能否改善實際防禦。

## 2. 歷史證據與轉向原因

### 2.1 已保存的歷史研究

本分支基礎的 [README](../README.md) 與 [Stage 5 報告](CoBRA_Causal_Probe_Stage5_Report.md) 已記載舊有 Keep／Replace probe、離線稽核及其證據邊界。這些是舊方案，不能當成新設計已完成。

另查閱 GitHub 上獨立的 Stage 8 分支（2026-12-28 查閱）：

- [Stage 8B 重新核對](https://github.com/Piyenparty/CoBRA-Byzantine-MARL/blob/3df1bae5f101aa209a7cc1becbbf382ddbf7cd73/analysis/stage8b_recheck_20261217/README.md) — `research/stage8-candidate-coverage`，SHA `3df1bae5f101aa209a7cc1becbbf382ddbf7cd73`，狀態 PARTIAL。
- [Stage 8 驗證損失](https://github.com/Piyenparty/CoBRA-Byzantine-MARL/blob/7fb8428592712901db523b0cb100b806fa56022a/analysis/stage8_validation_loss/20261217-1226/README.md) 及 [metrics.csv](https://github.com/Piyenparty/CoBRA-Byzantine-MARL/blob/7fb8428592712901db523b0cb100b806fa56022a/analysis/stage8_validation_loss/20261217-1226/metrics.csv) — `research/stage8-validation-loss-20261217-1226`，SHA `7fb8428592712901db523b0cb100b806fa56022a`，狀態 PARTIAL。
  - 在 16 個已用過的 Training Seeds（16 惡意、112 正常提交）及 S1 Top-2 條件下，LR A（統計）為 TP=16、FP=14；D（全部特徵）為 TP=16、FP=15。Recall 不變，FPR 由 12.50% 至 13.39%。未證明 5% FPR 下有改善。
  - 報告亦指出有號驗證損失差的正號不能直接當成惡意判定，且未完成正式新 Seed、長期訓練、線上防禦或共識驗證。
  - 以上數值來自該獨立分支的已保存報告及 CSV，不是此次重新執行所得。當時的 Filter 來源 Guard 未通過，不能宣稱正式原始防禦的完整重現。

12/28 討論文件另有早期 ANA 單向補判的彙總，指出額外攔截伴隨正常提交誤修復增加；該彙總的原始事件檔此次未逐筆核對，因此本文件不將其數值列為已驗證的新證據。歷史不同資料、攻擊及評估協定不得跨組直接比較。

### 2.2 改變研究方式的理由

過去僅在原防禦放行的提交上追加稽核，即使提高部分攔截率，也可能增加正常誤判，而且無法救回原本已誤拒的提交。現階段先用受控比較檢驗學習效果與統計特徵的關係，不急於再堆疊特徵、融合分數或補判門檻。

## 3. 研究範圍（目前共識）

| 保留 | 現階段新增 | 暫緩／不納入 |
|---|---|---|
| 原有 Stag Hunt、QMIX、Agent 數量、訓練參數及攻擊設定 | 同時評估原 Filter 接受／拒絕的提交 | 多環境異質性訓練、個人化策略、新增獎勵 |
| 原 CoBRA Filter、HDBSCAN 與既有統計特徵 | 相同條件下的 Keep／Replace、單一與聯合干預 | 統計補判、融合分數、正式判決門檻 |
| 原有中位數修復概念與歷史資料 | 按當輪訓練階段、狀態／合作情境分析效果 | 每輪最多稽核兩筆的硬性限制；QMIX 預測端／目標動作選擇端的分路消融暫不列為當前研究方向 |
| 原有委員選任與共識概念 | 因果證據具備增量價值之後才設計委員獨立重驗 | 第一階段正式改判與共識擴張 |

本文件不指定新的訓練超參數，也不修改任何既有程式或凍結實驗規則。現階段以架構與學術可行性討論為主，尚未啟動新 Pilot 或正式實驗。

## 4. 三項現階段研究方向

### 4.1 幾何偏離與實際學習傷害

在餘弦相似度、群集規模、緊密度、偏移程度相近的提交中，比較 Keep／Replace 的學習效益。

**目的：確認因果資訊是否具有原有統計篩選缺少的增量價值。**

假設 A、B 的餘弦相似度皆為 0.95，其他統計特徵相近，原 Filter 皆拒絕；若 A 經干預後 Keep 較好而 B 的 Replace 較好，兩者便可能需要不同處置。此為假設示例，不是實測結果；相同餘弦相似度也不代表完整 HDBSCAN 特徵完全相同。

### 4.2 雙向處置評估

同時研究原防禦接受及拒絕的提交，檢查是否有理由維持、修復或恢復原始 Q-value。

**目的：在修復有害提交的同時，降低不必要修復的風險，研究是否能改善防禦處置。**

### 4.3 群體因果效果

利用原 HDBSCAN 群集作為候選選取資訊，研究單一 Agent 效果及聯合替換效果。

**目的：檢查多筆提交的影響是否存在非加成性（協同或抵銷）。** 同一群集不代表必然存在交互作用，這是待驗證假設。

以群集 A、B 為例，四個分支同一初始狀態、其他提交固定：

| 分支 | A | B |
|---|---|---|
| KK | Keep | Keep |
| RK | Replace | Keep |
| KR | Keep | Replace |
| RR | Replace | Replace |

此處 KK／RK／KR／RR 表示 A、B 兩個 Agent 的干預組合，不是 QMIX 的預測端／目標端消融。四組使用共同替換參考集合，排除 A、B；否則替換基準自身的變動會混淆交互作用。以 Return 為例，令 E_A = J_RK − J_KK、E_B = J_KR − J_KK、E_AB = J_RR − J_KK，比較 I = E_AB − E_A − E_B；I 非零只是此條件下偏離加成的訊號，須評估不確定性與重現性，不能直接判定惡意結盟。

## 5. 情境依賴的因果驗證

先理解提交的學習效益是否不同，再研究相近統計偏離的建議處置是否可能隨訓練階段、State 或合作情境而不同。例如：相同 Stag Hunt 環境中，Agent 正在協同捕獵與彼此距離較遠可能涉及不同合作價值。

參考文獻：

- Jin et al., [Federated Reinforcement Learning with Environment Heterogeneity](https://proceedings.mlr.press/v151/jin22a.html), AISTATS 2022：研究異質環境的不同狀態轉移如何影響共同策略及效能。本研究僅借鑑學習效益可能與情境有關的觀點；**不引入多環境、不提供個人化策略、不進行跨環境的 Q-value 平均**。
- Du et al., [Situation-Dependent Causal Influence-Based Cooperative Multi-Agent Reinforcement Learning](https://doi.org/10.1609/AAAI.V38I16.29684), AAAI 2024（SCIC）：使用干預及條件互資訊評估特定情境下 Agent 動作對其他 Agent 的因果影響，並用於內在獎勵。本研究僅借鑑情境依賴觀點，**不採用 CMI 計算或額外獎勵**。

兩篇文獻的研究對象不同於 Byzantine Q-value 修復，均非新方法已有效的證據。

驗證設想：每個 Keep／Replace pair 先固定相同 Checkpoint、Replay 及評估條件，配對比較在原本事件情境發生的干預。完成後再依既有事件的訓練階段或合作狀態分組分析效果方向及大小。**不把同一筆 Q-value 移植至另一個 State 或環境。** 分組差異可能受模型狀態、攻擊或樣本組成影響，不能單憑分組差異證明情境本身造成效果差異。

## 6. Keep／Replace 受控干預

在同一次原有 Filter 執行後，複製完整 QMIX Checkpoint（Online、Target Network、Mixer、Optimizer、必要計數器及 RNG）、Replay／Batch、State、合法動作遮罩、共同評估設定等。僅在正式 Q-value 作用位置干預目標提交；其他 Agent 固定於原 Filter 處置。兩支線從共同初始狀態執行相同 QMIX 更新次數，正式訓練模型不變。

| 分支 | 目標 Q-value |
|---|---|
| Keep | 原始收到的提交，即使被原 Filter 拒絕 |
| Replace | 排除目標後，以其他通過篩選的提交之逐元素中位數替換；無可靠參考時記為不可稽核／不強制替換 |

替換的原因：沿用 CoBRA 既有修復動作作為反事實參考，不改變 Agent 數量及合作架構，也不預設中位數一定較佳。已接受集合仍可能包含惡意提交，故不能把中位數視為無污染真值。攻擊前真實 Q 或惡意標籤只能用於受控研究或評估，不能作為實際部署參考值。

需確認既有 probe 的梯度、Target、替換作用位置與正式更新的語意一致；不能因為現有 probe 已能執行就假定新設計等同正式防禦。

### 指標與解讀

| 指標 | 本版定義 | 解讀 |
|---|---|---|
| ΔLoss | L_Keep − L_Replace | 使用共同獨立驗證資料與一致規格，比較試更新後模型的驗證 Loss（非各分支自身訓練 Loss） |
| ΔJ | J_Replace − J_Keep | 使用共同評估情境及配對規格，比較試更新後模型的任務 Return |

兩個指標在本文件各自以正值代表 Replace 較有利、負值代表 Keep 較有利；接近零或結果不一致需標示不確定。歷史 probe 報告可能採相反的 Return 差符號，讀取時需以各該報告定義為準。

短期 Loss 改善不保證 Return 提升；參數差異不等於學習效益；效益較差不等於惡意身分。固定 Replay 的試更新不等於完整長期 QMIX 訓練。正式判決閾值留待後續設計。

## 7. 預期雙向防禦處置（尚未部署）

| 原 Filter | 因果證據 | 未來可考慮的處置 |
|---|---|---|
| 拒絕 | Keep 較有利 | 評估恢復原始 Q-value |
| 拒絕 | Replace 較有利 | 維持修復 |
| 接受 | Keep 較有利 | 維持保留 |
| 接受 | Replace 較有利 | 評估修復 |
| 任一 | 證據不足、接近零、結果衝突或缺乏可靠參考 | 不強制變更原判定 |

**表格僅是預期設計，不是現行決策規則。** 第一階段只蒐集證據與評估增量價值。後續須比較實際學習改善與正常誤修復成本，不能使用這張表直接當作惡意分類器。

## 8. 整體流程與共識層之定位

```text
Agent 提交 Q-value
  -> 原 CoBRA 統計篩選（保留特徵與接受／拒絕結果）
  -> Miner 在鏈下執行單一／聯合 Keep／Replace 試更新
  -> 共同獨立驗證、任務 Return、情境及群體分析
  [第一階段止於蒐集與分析證據]
  -> 若證實增量價值，再由 Miner 提出保留／修復建議
  -> Verifier 委員獨立重驗（鏈下運算）
  -> PBFT 類共識投票、入塊及確認最終處置（後續）
  -> 經確認後才供正式學習更新使用（預期）
```

**共識層目的是降低對單一 Miner 的信任依賴，而非提高 Causal 本身的判定準確度。**

未來預期：

1. Miner 提出共同證據包：原始 Q-value、Filter 結果、群集資訊、Checkpoint、Replay、評估規格、干預及參考集合、結果及最終處置；完整資料存於受控鏈下空間，鏈上承諾其版本與雜湊。
2. Verifier 使用相同來源獨立重驗，核對 ΔLoss、ΔJ、聯合效果與提案，簽署驗證結果。委員不是在不同環境中重新平均 Q-value。
3. 委員針對同一份具體提案投票，依既有選任／PBFT 概念設計；未達共識不得採用新提案。尚須設計證據可用性、可重現容差、拜占庭委員假設、回退、延遲、計算及傳輸成本。

資料雜湊只能核驗完整性，不能取代實際重算；共識一致亦不等於因果判定正確。原有共識模組需經實際程式與端到端測試核對，不能宣稱本設計已實現。

## 9. 未來驗證方向（非本次實作要求）

現階段先與教授確認問題與架構。後續若實作，優先確認：

- No-op、相同初始化／Replay／mask／RNG、共同評估資料、兩支線相同更新次數與正式模型不受修改。
- 原 Filter 接受／拒絕兩側、相近幾何特徵與不同情境；包含無攻擊對照、既有攻擊、獨立新 Seed，防止同一訓練來源造成資料洩漏。
- 比較原 CoBRA 與未來 Causal-assisted 處置；先檢驗因果特徵是否有額外辨識／解釋價值，再驗證 Return、Recall、FPR、Precision 及額外計算成本。Recall 必須在相同 FPR 約束或可比較的處置規則下解讀。
- 分開 Training Seed、Checkpoint、Submission Event、Evaluation Episode；不得把同一模型／Seed 的多個事件偽裝為獨立訓練樣本。
- 若在獨立資料無穩定增量效果、僅依賴 Oracle 參考才有效，或無法滿足可重現及合理驗證成本，不主張新方法優於原防禦；不為得到預期結論調整已凍結規則。

投稿方向仍為 IEEE ICC、GLOBECOM 等通訊領域會議；不代表已符合投稿驗收要求。

## 10. AI／協作者閱讀入口及證據規範

建議先讀本文，再讀同分支的：

- [專案 README](../README.md) 與 [AGENTS.md](../AGENTS.md)：基礎架構、實驗保存範圍及維護規範。
- [既有 causal_intervention.py](../pymarl2_BC/src/causal_intervention.py)、[run_causal_probe.py](../pymarl2_BC/src/run_causal_probe.py)、[nq_learner.py](../pymarl2_BC/src/learners/nq_learner.py) 與 [Stag Hunt 設定](../pymarl2_BC/src/config/envs/stag_hunt.yaml)：待核對及可評估重用的程式入口。
- [既有 Keep／Replace 分析提示詞](CoBRA_Causal_Keep_Replace_GPT_Prompt.md)、[Stage 2](CoBRA_Causal_Probe_Stage2_Report.md)、[Stage 5](CoBRA_Causal_Probe_Stage5_Report.md)、[共識接入稽核](CoBRA_Consensus_Causal_Integration_Audit.md)；這些反映歷史設定，不能取代 12/28 新方向。
- 本文第 2 節的獨立 Stage 8 SHA 與結果連結。

main 初次匯入範圍缺少部分 Biscotti 與 Bridge 來源；[README 的離線驗證說明](../README.md#離線-cpu-驗證) 及 [第三方授權說明](../THIRD_PARTY_NOTICES.md) 已說明限制。不可將缺少的模組、未推送 WSL 資料、歷史 smoke 或本地 Hash 當成已完成端到端獨立驗證。

提供給 AI 的建議提問：

> 請先讀取此研究方向文件，對照指定 commit 的 README、現有程式及既有實驗報告。以 12/28 的三項研究設計為準，區分已實測、研究假設與待實作項目。針對因果干預與共識定位提供可行性及理論限制評估，不要把舊版單向補判或 QMIX 分路消融視為當前設計，不要直接修改程式碼或把既有結果當成新方法的實驗證據。

本次未新增程式、未執行測試或訓練、未更動正式主分支及歷史實驗產物。
