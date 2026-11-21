# CoBRA 原始碼架構分析與擴充指南

分析日期：2026-10-26。範圍為此工作目錄的現有原始碼；本文件不是論文正確性證明，也不是完整多節點執行報告。以下區分直接可見的程式行為、由程式推得的風險，以及建議設計。本次僅新增文件，未修改研究演算法。

## 1. 專案究竟在研究什麼

核心問題是：合作式多智能體強化學習的訓練資料遭到部分參與者毒化時，能否用異常偵測、穩健替代值、節點聲譽與分散式協調，降低對團隊策略的損害？

目前最準確的實作描述是「在集中式、共享參數的 QMIX 訓練器中模擬部分代理的 Q 值毒化，再接入由 Biscotti 改造的 Go 節點與 Python 防禦器」。不能單憑檔名把它描述為八個獨立模型進行完整聯邦訓練。

這裡有三種不同的『聚合』，必須分清楚：

| 層次 | 輸入與輸出 | 目的 |
| --- | --- | --- |
| 防禦資料聚合 | 多代理 Q 向量 → 接受名單、逐座標中位數 | 找可疑資料及產生替代值 |
| QMIX mixing network | 各代理所選動作的 Q 與全域 state → Q_tot | 學習團隊價值，產生訓練 loss |
| Go 區塊與投票流程 | 更新、提案、票與 stake → 區塊／結果檔 | 協調節點、記錄及傳回結果 |

Q_tot 是一個會學習的非線性函數輸出，不等於中位數或普通平均。安全過濾與 QMIX 有不同的數學意義。

## 2. 系統結構與真正的入口

```mermaid
flowchart TD
    A[support/run_training.sh] --> B[training_launcher.py → src/main.py]
    B --> C[run/run.py]
    C --> D[ParallelRunner 與 stag_hunt]
    D --> E[ReplayBuffer]
    E --> F[NQLearner]
    F --> G[共享 GRU 產生 Q]
    G --> H[毒化部分代理 Q]
    H --> I{episode 符合同步條件}
    I -->|是| J[BlockchainBridge / JSON 信箱]
    J --> K[Go 節點與 our_defense_aggregator.py]
    K --> L[接受名單與替代 Q]
    L --> M[僅替換未被接受代理的 Q]
    I -->|否| N[保留本次毒化 Q]
    M --> O[QMIX → TD loss → Adam]
    N --> O
    O --> P[同步回合另送 Q_tot 記錄提案]
```

主要原始碼位置：

| 檔案 | 職責 |
| --- | --- |
| `pymarl2_BC/src/main.py` | 合併 YAML、命令列參數及 Sacred 實驗 |
| `pymarl2_BC/src/run/run.py` | 建立環境、buffer、controller、learner，執行收集／訓練／評估 |
| `pymarl2_BC/src/runners/parallel_runner.py` | 多程序環境互動 |
| `pymarl2_BC/src/controllers/basic_controller.py`、`n_controller.py` | 共用 agent 模型，組裝輸入與選動作 |
| `pymarl2_BC/src/modules/agents/n_rnn_agent.py` | Linear → GRUCell → Linear，輸出離散動作 Q |
| `pymarl2_BC/src/learners/nq_learner.py` | 攻擊、防禦串接、指標、TD 更新，目前責任過多 |
| `pymarl2_BC/src/modules/mixers/nmix.py` | 目前 qmix 設定實際使用的 Mixer |
| `pymarl2_BC/src/learners/bc_bridge.py` | Python／Go 間檔案協定 |
| `biscotti/ML/Pytorch/client.py`、`client_obj.py` | 嵌入 Go 的舊 Python 介面，轉接 Q 資料 |
| `biscotti/DistSys/krum.go` | 實際呼叫外部防禦器、回傳結果；名稱不代表目前執行標準 Krum |
| `biscotti/DistSys/our_defense_aggregator.py` | 現行 HDBSCAN 防禦及中位數替代值 |
| `biscotti/DistSys/honest.go` | 更新／區塊處理、stake 結算、回應檔 |
| `biscotti/DistSys/main.go` | RPC、角色、時限及 Q_tot 投票 |
| `support/` | 環境相容性與啟動，不是新的研究演算法 |

`hybrid_aggregator.py`、`blockdfl_aggregator.py` 存在，但 `krum.go` 的現行呼叫固定指向 `our_defense_aggregator.py`。`BC_defense.py` 是未匯入主訓練路徑的縮排不完整片段，不應當作現行防禦入口。

## 3. 當前實驗設定

設定合併順序為 default → env → algorithm → 命令列覆寫。因此環境檔的 `t_max=2050000` 最後被演算法檔的 `1050000` 覆蓋；已輸出的 `support/runtime/training-config.txt` 亦顯示後者。

| 項目 | 有效值／行為 |
| --- | --- |
| 環境 | stag_hunt，20×20 格子、8 個代理、8 隻 stag、0 隻 hare |
| 單回合上限 | 200 步 |
| 動作數 | 當前設定為 6，包含移動、停留與捕捉 |
| 平行環境數 | 8；不同於每個環境中的 8 個代理 |
| Replay buffer | 最多 1000 個 episode |
| 訓練批次 | 128 個 episode |
| 模型 | 共享 GRU，hidden size 64；QMIX mixer embed size 32 |
| 最佳化 | Adam，learning rate 0.001 |
| 折扣與 TD | gamma 0.99、TD-lambda 0.5 |
| 探索 | epsilon 從 1.0 衰減至 0.05，anneal time 100000 |
| 攻擊 | learner 寫死 advanced、traitor_ids=[1]、sgn、無 noise |
| 防禦 | learner 寫死開啟，episode 編號能被 100 整除才執行 |
| 模型儲存 | save_model=False；即使 interval=100000，預設仍不存模型 |

`episode` 每輪增加 `batch_size_run=8`，所以可命中的正同步編號為 200、400、600……；不是每 100 次 learner 更新。第一個 learner 更新約在累積 128 個 episode 時發生，當次傳入的 episode 是更新前的計數。當步數長度改變時，不能直接把 episode 間隔視為固定環境步數間隔。

## 4. 學習的數學與資料形狀

記 B 為取樣 episode 數、T 為批次序列長度、N 為代理數、A 為動作數。網路輸出是 `[B,T,N,A]`，攻防對 `mac_out[:, :-1]` 操作，略去最後一個 bootstrap 時刻。

每個代理用自身觀測、上一個動作及自己的 recurrent hidden state 產生 Q。當前 `obs_agent_id=False`；所有代理仍共享同一套神經網路參數，差別來自輸入及 hidden state。

learner 取實際執行動作的 Q，得到 `[B,T-1,N]`，再和全域 state 一起送入 mixer，輸出 `[B,T-1,1]`。Mixer 用 state 產生權重，預設以絕對值保證混合權重非負。它沒有接收 stake 作為輸入。

訓練使用 target network、Double-Q 動作選擇與 TD-lambda target；主要 loss 為有效時間步上的 `0.5*(Q_tot-target)^2`，用 filled／terminated mask 排除無效部分，再反向傳播、梯度裁剪及 Adam 更新。

重要影響：毒化值經 detach 寫入；從 JSON 回來的替代值也不保留原網路計算圖。因此被覆寫位置不再直接提供原本的 agent Q 梯度，但 mixer 和未覆寫位置仍可能受到 loss 影響。因為參數共享，不能說『只改壞人的網路』。本地中位數 fallback 則可能有不同的梯度路徑，應另行測試及明確規定。

攻擊是在 replay batch 重新計算 Q 時插入，沒有直接在環境執行時強制壞人採取惡意動作。評估走 controller 選動作，不走 learner 的毒化段；目前測到的是毒化訓練之後策略的表現，而非持續在線攻擊下的執行表現。

## 5. 攻擊器實際如何運作

advanced 攻擊先取得已知 honest_ids 的 Q 平均 μ，預設方向 Δ=-sign(μ)。它針對每個 batch／時間／惡意代理位置搜尋 λ，使候選值 `μ+λΔ` 滿足與 μ 的 L2 距離不超過 `1.5 × 誠實代理最大距離`。搜尋範圍是 0 到 20，做 8 次二分搜尋。

這是能看到誠實 Q 的攻擊者模型；現實系統是否提供此資訊，要在實驗假設中另行說明。當前只有一個攻擊者，不能用這個預設直接證明對多個共謀者的效果。

baseline 攻擊分在 `src/attacks/baselines/`，factory 建立攻擊物件，adapter 將每個代理的 `[B,T-1,A]` 展平為一列再呼叫 `craft()`。這是現有結構中比較清楚的擴充介面。

不同攻擊的範數紀錄不完全可比：advanced 記錄局部動作向量距離的平均，baseline 記錄整個展平向量距離。比較前須統一規格。partial 模式雖限制傳入 craft 的 updates，adapter 仍傳入由誠實 Q 算出的 `w_re` 與歷史資訊；每個攻擊是否使用它，須逐一審核後才能宣稱嚴格的部分知識設定。

## 6. 防禦的假設與限制

現行 `run_hdbscan_filter()`：

1. 對每個特徵扣除跨代理中位數。
2. 計算代理向量間的 cosine distance，以 HDBSCAN 分群，min_cluster_size=2。
3. 優先把 noise（label=-1）當作安全基準；沒有 noise 則選整體標準差最高的群。
4. 從基準計算中位數及距離門檻。
5. 某群同時『內部非常接近』及『偏離安全基準』才拒絕；超過 `max(2, floor(0.4*N))` 大小的群直接放行。
6. 輸出接受名單，對原始、未去中心化的接受 Q 計算逐座標中位數，作為替代值。

判斷建立在『共謀者相似，正常探索者較分散』的假設。這不是 HDBSCAN 自動知道誰誠實：正常合作也可能產生接近的 Q，單一惡意離群者也可能被視為 noise 而放行。預設單一攻擊者尤其需要獨立驗證。

此外，目前將整批時間及動作展平，沒有把 filled mask、不可用動作遮罩傳給防禦器；不同狀態、padding、動作可用性與 batch 長度可能影響距離。更換環境時，不能假設沿用門檻仍合理。

程式日誌稱『HDBSCAN 與 Median 交集』，但現行主路徑是 HDBSCAN 名單加上中位數替代值，沒有看到額外 median 篩選名單再做交集。方法名稱應跟實際運算一致。

## 7. Python 與 Go 的資料協定

| 檔案 | 寫入者 → 讀取者 | 內容／用途 |
| --- | --- | --- |
| request_node_i.json | bc_bridge → client 或防禦器 | episode、agent_id、展平 Q |
| request_node_i.lock | client 以 rename 搶取 request | 代表已領取資料 |
| tmp_hybrid_input.json | Go → 外部防禦器 | Go 收集的更新陣列 |
| qval_filter_response.json | 防禦器 → Go | 接受 agent ID、替代 Q、episode |
| response_node_i.json | Go／Python client → bc_bridge | 回傳結果，寫入者的 schema 不完全相同 |
| stakes.json | Go → bc_bridge | 節點 stake 陣列 |
| qtot_proposal.json | learner bridge → Go watcher | episode、Q_tot、shape |
| qtot_consensus.json | Go → 結果記錄 | 僅 episode；learner 不等待它 |

資料都在固定 `/dev/shm/shared_sync`，代表目前是共享檔案系統耦合；Go 有 RPC 並不意味著整套 PyMARL 橋接已可直接部署到多台機器。

防禦器優先直接讀 request JSON，另把 Go 傳入的更新位置全部放行；真正 Q 篩選結果走 sideband 檔。若沒有 request JSON 才改為對 Go 更新做 fallback 篩選。兩條路徑語意不同，應在實驗日誌中分開。

`client.py` 不按固定 node ID 讀檔，而是掃描 0..7，誰成功 rename 誰拿走資料。`honest.go` 的 SourceID 卻使用 Go 節點自己的 ID；因此 fallback 路徑把 SourceID 視為代理 ID 的做法有身分錯配風險。同時 request 被改名後，直接掃描 JSON 的防禦器可能只看到部分代理。這些是由讀寫流程推得的競態風險，尚未以完整節點實驗量化發生率。

## 8. 區塊鏈、stake 與 Q_tot 投票能保證什麼

Go 保留了區塊、更新承諾、簽章、RPC、角色選取與 stake 機制。stake 結算會對接受者加 1、拒絕者減 5，限制在 1..100，且記錄已結算 episode。角色選取會讀 stakeMap。

但 learner 雖透過 bridge 收到 stakes，實際沒有用它來加權 Q 或 loss；`consensus_mode` 也只進入紀錄，沒有選擇不同演算法分支。設定環境變數的名稱不能當作已完成方法切換的證據。

Q_tot 投票部分有明確限制：`ProposeAggResult()` 及 watcher 直接產生 Agree=true；投票訊息只有 episode、sender_id、agree，沒有綁定 Q_tot 的內容雜湊；計票函式沒有看到有效成員範圍及簽章檢查。達到 `floor(2*N/3)+1` 就寫共識檔，訓練 meanwhile 已繼續使用 Q_tot。

因此這段適合描述為『非同步贊成票與完成記錄原型』。它沒有證明提案數值正確，也不能單憑這段宣稱可抵抗惡意 aggregator 或具備完整 PBFT 安全性。此判斷限於 Q_tot 附加流程，並非說 Go 全部區塊機制都沒有簽章。

另外，`krum.go` 在 computeScores 階段已可寫出 bridge 回應，learner 沒有核驗區塊包含證明。取到 response 不等於已驗證該資料完成區塊共識。

## 9. 需要優先處理的問題

| 優先級 | 原始碼證據 | 影響與處置方向 |
| --- | --- | --- |
| P0 | bc_bridge 的等待迴圈只要求非空 accepted_indices，不比對 episode | 舊結果可被當成本輪結果；加入 run_id、round_id、輸入 hash 及 shape 驗證 |
| P0 | request 逐個發布；client rename；防禦器掃剩餘 JSON | 半批次、不同回合或身分混淆；採 immutable round manifest 和明確 node-agent mapping |
| P0 | Go 在計分階段回應；Q_tot 不等待且直接同意 | 明確區分 filtered、proposed、committed 狀態，不把早期回應當成共識完成 |
| P0 | 多處共用固定檔名與固定 .tmp | 多節點可能互蓋；每 run／round／writer 獨立命名並定義單一提交者 |
| P1 | bridge timeout 接受所有代理；Go 子程序失敗可選第 0 筆 | 實驗繼續不代表防禦成功；記錄 fallback reason，讓策略可選且可統計 |
| P1 | learner 的 honest_ids 只在 attack_mode != none 時定義，防禦診斷卻直接使用 | 切換無攻擊且碰到防禦回合可能出現 UnboundLocalError；基線需先修此處 |
| P1 | client_obj 的 krum、roni、median、trimmed mean、noise 多為零值占位；init 固定 153600 | 不可當作完整原始 Biscotti ML 實作；改維度／批次前追查所有固定大小 |
| P1 | 153600=128×200×6；實際 T 會隨批次截斷 | Go 維度契約需要動態宣告、檢查，不可只依靠恰好相符的預設 |
| P1 | 防禦使用未遮罩展平資料；單一惡意者可能是 noise | 驗證 false positive／false negative 及不同長度、角色的穩健性 |
| P1 | attack、traitor、sync interval 寫死在 learner；預設不存模型 | 改為設定欄位，保存完整有效設定與模型 |
| P2 | attack log 的 current_step 無賦值；類型固定寫 mixed | 目前可能全是 step=0 且標籤不符；使用 t_env／update_id 及真實方法名 |
| P2 | CSV 多寫在工作目錄並 append，缺少 run ID | 不同種子或方法混入同一資料；統一實驗輸出目錄 |
| P2 | td_error_abs 實際從平方誤差變數取值 | 圖表名稱可能誤導；定義並校準每個指標 |

bridge 的 `nan_to_num` 只對送出的 tensor 建立清理後值；learner 原張量不因此全面被清理，不能當作整條訓練的 NaN 防線。回傳接受 ID 亦應驗證整數、唯一性與範圍。

聚合器以向量長度眾數排除部分不一致資料，並以 episode 眾數標示結果；它沒有真的把同長度但不同 episode 的輸入隔離。同長度不是同一輪的證據。learner 註解宣稱 bridge 已做 stale 檢查，與實作不符。

## 10. 如何解讀實驗與理論紀錄

回報曲線回答『學到的策略表現如何』；偵測率回答『名單是否抓到指定攻擊者』；耗時回答『代價多少』。三者不能互相替代。

目前 detection_log 中的 rho_M 是惡意者逃脫比例，rho_H 是正常者保留比例。理論診斷則比較攻擊 Q 與用誠實均值替換後的反事實 Q，經 mixer 後取均值再計算差距；它不是直接比較防禦後 Q_tot 與真實最優 Q_tot。

這些比值與 bound_satisfied 可以作為診斷紀錄，不能單靠程式中有公式就宣稱定理被驗證。須先對齊聚合算子、範數、平均順序、mask、攻擊知識及假設；非線性的 QMIX 不能直接套用未證明適用於它的平均聚合界限。取均值後再算差也可能抵銷不同樣本的誤差。

推薦實驗組別是無攻擊無防禦、僅攻擊、本地防禦、相同防禦接 Go 四組；另做 HDBSCAN、替代值、stake、同步頻率的消融。這是後續計畫，現有 none 模式問題修正前不能直接把四組視為可用。

每組保存固定種子集合、有效設定、來源版本、攻擊名單、回報、接受名單、timeout／stale／fallback 次數、各階段耗時與模型。至少測試單一、多個共謀及正常但差異很大的代理。

## 11. 未來新增功能的修改位置

| 想加的功能 | 主要位置 | 必須一併考慮 |
| --- | --- | --- |
| 新攻擊 | attacks/baselines/base.py、factory.py、adapter.py | 知識範圍、輸入形狀、預算、隨機種子與梯度規格 |
| 新防禦 | 先抽出 our_defense_aggregator 的純函式與 registry | 傳入 mask／context，輸出 agent ID、替代值、診斷，不讓函式自己操作共享檔 |
| 新環境 | envs/MultiAgentEnv、envs registry、config/envs | 離散動作、state／obs 定義、動作可用性；連續控制需另改學習器 |
| 新 agent 模型 | modules/agents 與 registry、controllers | recurrent state、輸入輸出形狀與 checkpoint 相容性 |
| 新 mixer／學習演算法 | modules/mixers、learners 與 registry | 原攻防假設是否仍適用；不要只把名字切到另一個 learner |
| stake 加權 | Go stake 與 learner／mixer 的明確介面 | agent-node 對應、版本、更新時點及對 QMIX 單調性的影響 |
| 更多代理 | env config、client、client_obj、Go 角色與維度 | 8 代理掃描上限、固定長度、N² 距離及通信成本 |
| 真正多機／共識門控 | bridge transport、Go proposal／vote／commit | 對內容簽章、round 身分、quorum 成員、故障與重試語意 |
| dashboard／圖表 | 從統一 run log 讀取 | 先修正指標及 run 隔離，否則只是更容易看錯資料 |

建議把主流程拆成：`Attack.apply(q, context)`、`Defense.evaluate(q, mask, context)`、`Transport.submit(request)`、`Metrics.record(event)`。這些是建議介面，目前尚未實作。真實惡意名單只提供給攻擊模擬及評估，防禦不得透過 context 偷看到答案。

建議每個 round 請求至少含 schema_version、run_id、round_id、episode、t_env、agent_ids、tensor_shape、payload_hash、mask；回應包含相同身分、accepted_agent_ids、replacement_shape、status、reason 及所依據的輸入 hash。若宣稱已共識，再附可驗證的決議內容與參與者資訊。

## 12. 建議實作順序與驗收

1. **建立可信基線**：把攻擊／防禦設定移出函式，修 none 模式、模型儲存及日誌。驗收：相同種子設定可重跑、實際完成至少一次 learner 的 backward／step。
2. **修資料協定**：run／round 隔離、批次完整發布、身分映射、stale 驗證、fallback 可觀測。驗收：舊回應、部分批次、錯 shape、節點逾時都有明確結果。
3. **獨立比較演算法**：本地防禦與 Go 路徑使用同一批輸入及同一純函式。驗收：過濾結果一致，並能分開量測演算法成本與分散式成本。
4. **確立共識用途**：選擇僅記錄，或真正門控訓練；後者須驗算／驗證內容，拒絕不同內容使用同一 episode 的提案。驗收：偽造票、不同提案、節點故障不會被誤報成功。
5. **加入新研究功能**：新攻擊、防禦、環境或 stake 策略，每次只改一個研究因素，做多種子與消融比較。

重點測試應涵蓋：攻擊維度及預算、接受名單 ID 映射、對未知／重複 ID 的拒絕、舊回應拒絕、缺節點、相同與零向量、正常群集與惡意離群者、有限 loss／gradient、受控多節點 round。這些是建議驗收，不能當成本次已通過的測試。

效能估算：當 B=128、有效時間=200、N=8、A=6，單輪 Q 有 1,228,800 個數。float32 原張量約 4.69 MiB；JSON 會更大，轉 NumPy／JSON 還會複製及 CPU 同步。HDBSCAN 先算代理間距離，成本隨 N² 和展平特徵長度增長。擴至 32 代理前應先量測序列化、記憶體、Go 承諾計算及同步等待成本。

## 13. 目前已驗證與仍未知的範圍

前次環境作業已確認 WSL、Python 依賴、Go 編譯／說明模式、設定解析與聚合器匯入，並完成一回合 200 步與評估。該短程測試 batch 不足 128，沒有驗證 learner 更新，也沒有驗證八節點端到端同步。

本次工作是跨模組靜態分析，沒有長時間訓練、沒有量測防禦成功率、沒有驗證論文或補造研究結果。文件中的競態及維度問題是明確的程式風險，發生條件仍需受控整合測試確認。

閱讀順序建議：`src/main.py` → `run/run.py` → controller／agent／nmix → `nq_learner.py` → `bc_bridge.py` → `our_defense_aggregator.py` → `krum.go`／`honest.go` → `main.go` 的 Q_tot 投票。先掌握單一 learner 更新，再追 Go 的節點生命週期，會比從大型 main.go 開始更容易理解。
