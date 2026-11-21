# CoBRA Stage 5 共識證據可核驗性與資料治理稽核

Stage 5 實作離線、只觀察的候選稽核。正式 Learner、原始 HDBSCAN、Go Miner／Verifier、PBFT、VRF 與 Stake Settlement 都沿用現有程式。沒有執行線上鏈或遠端 Verifier 重算。

## 現行資料交接

正式同步輪由 BlockchainBridge 寫出各 Agent 的 episode、agent_id 與攤平 Q-value。Go 的條件路徑呼叫 Python HDBSCAN，回傳 accepted IDs、clean_q_values 和 episode。原始 response 不攜帶格式完整的 submission hash、training snapshot 或 Replay。PBFT 類型的 Q_tot 表決另外讀提案檔，票只綁 episode 與 sender ID，沒有 Stage 5 的 evidence schema。詳細資料流、時序及 Stake 身份缺口見 [Stage 3 共識接入稽核](CoBRA_Consensus_Causal_Integration_Audit.md)。

| 證據 | 需要的輸入 | 現有 Miner／Verifier 可取得性 |
|---|---|---|
| Tier 0 | 每個 Agent 的原始 Q submission、shape/dtype/Agent 順序、accepted IDs、HDBSCAN labels、分數、門檻、觸發協定 | Miner 的共享檔可看到 submission，原始檔案省略部分 shape 與 dtype。需要新版 manifest、事件時間與同版提交的資料可用性，才能讓獨立 Verifier 核對。同一份完整資料到位時，本層可獨立重算。 |
| Tier 1 | Tier 0，加首批 Replay 的 obs／Global State／actions／mask／rewards、Online／Target MAC 與 Mixer、Adam、訓練計數、RNG、程式與版本 | 本地 Learner 有資料。Go 的既有交換介面不供 Verifier 取得這些資料，也沒有模型輸入張量的重算 RPC。 |
| Tier 2 | Tier 1，加 K 次有序 Replay batches、留出觀測、環境與 runner 版本、完整逐集 seeds 與配對回報 | 本地 Probe 有條件重算。遠端還需資料下載、環境相容性、確定性和可接受誤差；成本最高。 |

## 本地 Evidence Contract

樣本見 [Tier 1 JSON](../pymarl2_BC/results/causal_stage5_tier1.json) 及 [V3 Smoke Deep Audit JSON](../pymarl2_BC/results/causal_stage5_v3_smoke/causal_stage5_smoke_deep_audit.json)。正式 round_id 以 null 標示未取得。submission_id 是整份本地提交的 tensor SHA-256。target_agent_id 對應候選 ID。物件保存 original_hdbscan_decision、original_hdbscan_reason、shadow_trigger_reasons、candidate_selection_reason、reference_type、reference_agent_ids、submitted_q_hash、reference_q_hash、model_snapshot_hash、optimizer_snapshot_hash、replay_batch_hash、K、intervention_mode 與逐集 evaluation_seed_list。model_snapshot_hash 是包含四個網路、Adam、RNG、設定和計數器的整體本地快照摘要，optimizer_snapshot_hash 另標識 Adam。Tier 1 的 evaluation_seed_list 為 null，因該層無 rollout。Tier 2 另記後續 batch hashes 和 holdout batch hashes。原始決策及 shadow_decision_applied=false 隨結果保存。shadow_recommendation=audit_only。

### Canonical 編碼

- evidence schema 為 stage5-evidence-v1。Python JSON 按 key 排序、UTF-8、無多餘空白。浮點沿用 CPython JSON 的 binary64 可往返字串表示，不另行量化。禁止 NaN 與 Infinity。這是已測的 Python profile，跨語言需要相容性測試與版本遷移規則。
- Tensor 用原 dtype 的 little-endian、CPU、contiguous C-order bytes。標頭保存 shape、dtype、device、order、schema，標頭 JSON 加一個換行後接原 bytes，再計算 SHA-256。候選中位數遇空集合、無效 ID 或相關值非有限時標記 reference_unavailable，跳過替換。
- JSON 證據的 evidence_payload_hash 從去除本身、evidence_bytes、timing 的 payload 計算。計時是獨立遙測。協定雜湊對凍結檔案的原始 bytes 計算。來源程式 SHA-256 是本次執行檢查的一部分。

### 四種保證

| 性質 | 本次狀態 |
|---|---|
| Hash Integrity | 相同輸入及編碼可重算相同 hash，重要欄位改動會改變摘要。只驗證已提供內容。 |
| Reproducibility | 本機可用固定 seeds、Replay／模型初始化、原始環境與 CPU 協定重跑。其他 runtime、浮點路徑及硬體仍需容差驗證。 |
| Independent Verification | 尚未實作遠端取回原始張量、模型、Replay 或環境資料的服務。僅憑摘要不能重算。 |
| Byzantine Trustworthiness | 仍需具簽章的提交、經驗資料來源證明、訓練狀態與 round 的對應、獨立 Verifier quorum 和程序規則。Hash 無法證明 Miner 誠實執行。 |

## 儲存與共識部署

可在未來的共識紀錄中保存協定版本、round／submission 識別、承諾雜湊、簽章或經審核且適當彙整的狀態。大型 Q 張量、模型、優化器、Replay 和環境資料應留在受控的鏈下物件儲存。鏈上只保存內容識別與存取授權證據。區塊不可變性與原始 Replay 的刪除、授權撤回不相容。對未取得的 round 或 Node ID 保留未知，現有 CoBRA Agent index 缺少可驗證的 Go node 身份映射。

Replay 含原始經驗。將它發給所有 Verifier 會偏離降低原始資料傳輸的目標，並帶來隱私、通訊與保留風險。若研究允許，需要最小範圍授權、到期刪除、版本化加密、存取稽核與明確成本預算。即使內容只有 hash，仍可能形成可關聯的活動紀錄。本次沒有上鏈或儲存真實 IoT 資料。

先將選定 evidence 鏈下保存，可做週期性或爭議性查核。正式訓練以原有回覆繼續。若未來要求嚴格獨立核驗，可先優先考慮資料邊界較小的 Tier 0，Tier 1 需驗證資料可用性後再議。Tier 2 的 paired rollout 成本，以及網路、簽章、資料下載和共識延遲，應分開量測。事後稽核能支援下一輪決策研究，不回寫本輪接受、模型或 Stake。
