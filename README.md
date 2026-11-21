# CoBRA 研究專案

CoBRA 在 Stag Hunt 多智能體環境研究 Byzantine Q-value poisoning、防禦聚合與分散式驗證，並透過配對因果干預量測單一 Agent 的 Q-value 對學習更新、動作與回報的影響。

| 路徑 | 用途 |
| --- | --- |
| [pymarl2_BC/src](pymarl2_BC/src) | PyMARL2 訓練入口、Runner、Replay、Controller、Agent、QMIX Mixer、Learner 與 YAML 設定。Advanced Attack 位於 `learners/nq_learner.py`，另有 `attacks/baselines/`。 |
| [biscotti/DistSys](biscotti/DistSys) | Go 節點、區塊、驗證與角色選擇、PBFT 類型票決、Stake 結算及 Python 防禦聚合。HDBSCAN 使用 scikit-learn 的實作。 |
| [bc_bridge.py](pymarl2_BC/src/learners/bc_bridge.py) 與 [biscotti/ML/Pytorch](biscotti/ML/Pytorch) | 訓練端序列化 Q-value，經共享目錄與 Go／Python 驗證聚合交換資料。同步回覆供 Learner 使用，Q_tot 提案另有非同步票決。 |
| [support](support) | WSL 訓練與 Go 編譯包裝器、依賴及來源基準檢查。 |
| [analysis](analysis) 與 [results](pymarl2_BC/results) | 研究報告、因果實驗證據、凍結協定及保留的圖表。 |

## 因果實驗

| 階段 | 程式與驗證 | 已保存的證據 |
| --- | --- | --- |
| Stage 1 | [run_causal_probe.py](pymarl2_BC/src/run_causal_probe.py) 與 [test_causal_intervention.py](pymarl2_BC/src/test_causal_intervention.py) 是目前保留的共用入口及測試。 | [Warmup 5](pymarl2_BC/results/causal_probe.json)、[Warmup 40](pymarl2_BC/results/causal_probe_warmup40.json)，歷史核對見 Stage 2 報告。 |
| Stage 2 | 同上，另有 [causal_intervention.py](pymarl2_BC/src/causal_intervention.py) 與 [causal_diagnostics.py](pymarl2_BC/src/causal_diagnostics.py)。 | [Keep／Replace Pilot 與重跑設定](analysis/CoBRA_Causal_Probe_Stage2_Report.md) |
| Stage 3 | [run_causal_stage3.py](pymarl2_BC/src/run_causal_stage3.py)、[test_causal_stage3.py](pymarl2_BC/src/test_causal_stage3.py)。 | [方向位移、梯度對照及零攻擊控制](analysis/CoBRA_Causal_Probe_Stage3_Report.md) |
| Stage 4 | [run_causal_stage4.py](pymarl2_BC/src/run_causal_stage4.py)、[causal_stage4.py](pymarl2_BC/src/causal_stage4.py)、[test_causal_stage4.py](pymarl2_BC/src/test_causal_stage4.py)、[plot_causal_stage4.py](pymarl2_BC/src/plot_causal_stage4.py)。 | [跨 seed 評估、參考規則與圖表](analysis/CoBRA_Causal_Probe_Stage4_Report.md) |
| Stage 5 | [run_causal_stage5.py](pymarl2_BC/src/run_causal_stage5.py) 與 [test_causal_stage5.py](pymarl2_BC/src/test_causal_stage5.py)。 | [離線 Shadow Audit、凍結協定及已保存的 smoke／Tier 1 證據](analysis/CoBRA_Causal_Probe_Stage5_Report.md)。正式共識接入及完整驗證仍待完成。 |

### 離線 CPU 驗證

首批 GitHub 匯入範圍暫缺授權審查中的 Biscotti 與 Bridge 原始碼。從這個版本 clone 後，須在本機補齊相同版本的來源，才能執行完整 CoBRA 共識、全部因果測試及完整凍結協定檢查。待確認項目見[第三方授權說明](THIRD_PARTY_NOTICES.md)。

目前 Windows 環境實測為 Python 3.11.5、PyTorch 2.7.1+cpu、NumPy 1.26.4、scikit-learn 1.6.1。使用 [CPU 環境依賴](support/requirements-causal-windows.txt)，在專案根目錄開啟 PowerShell。

```powershell
python -m venv .causal-venv
.\.causal-venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1+cpu
.\.causal-venv\Scripts\python.exe -m pip install -r support/requirements-causal-windows.txt
.\.causal-venv\Scripts\python.exe -m pip check
.\.causal-venv\Scripts\python.exe -m unittest discover -s pymarl2_BC/src -p 'test_causal*.py'
```

環境已存在時直接執行後兩項。以各報告的 seed 與參數重跑時，先建立獨立的 `local-runs/<run-id>/`，將命令中的輸出 JSON、CSV 與圖表路徑全部改到該目錄。Stage 5 的 `--protocol` 仍應讀取保存的協定。每次執行記錄 commit、完整命令、seed、套件版本、輸入來源與 SHA-256；模型、Replay、原始日誌另存。

Stage 1 兩份歷史 JSON 記錄了完整參數。以下用目前的共用入口重跑同組參數。歷史 JSON 記錄的 HDBSCAN 檔案雜湊與目前檔案不同，重跑結果應標為目前來源的驗證。

```powershell
$probeRun = Join-Path 'local-runs' ([guid]::NewGuid().ToString())
New-Item -ItemType Directory -Path $probeRun | Out-Null
.\.causal-venv\Scripts\python.exe pymarl2_BC/src/run_causal_probe.py --output "$probeRun/stage1-warmup5.json" --seeds 11 23 37 --warmup 5 --replay-episodes 8 --batch-size 2 --eval-episodes 4 --k 0 1 5 20
.\.causal-venv\Scripts\python.exe pymarl2_BC/src/run_causal_probe.py --output "$probeRun/stage1-warmup40.json" --seeds 11 23 --warmup 40 --replay-episodes 8 --batch-size 2 --eval-episodes 4 --k 0 1 5 20
```

### WSL 訓練與 Go 節點

[環境與操作說明](support/README.md) 記載既有 WSL2 Ubuntu 驗證使用 Python 3.8.20、CPU PyTorch 1.12.1、Go 1.20.14，且 Go 的 CPython 橋接依賴 Python 2.7 與 CGO。從新 clone 開始，須先準備 `support/runtime/py38` 與 `support/runtime/go-py27`，再執行 `support/install_python.sh`、`support/build_blockchain.sh`、`support/verify_linux.sh`。

完整節點流程需以受控方式取得 `biscotti/DistSys/commitKey.json` 和 `pKeyG1.json`。現有兩檔含非空的 `Skey` 欄位，應留在 Git 範圍之外。檢查共享目錄及既有結果後，依支援文件在獨立終端機執行 `support/run_nodes.sh` 與 `support/run_training.sh`。原始入口將結果寫入 `pymarl2_BC/results`，長訓練宜使用獨立 clone 或工作樹。上游 [PyMARL2 README](pymarl2_BC/README.md) 保留作為來源說明，其中部分 SC2／Football 設定與腳本在目前快照缺席。

研究狀態另見 [共識接入稽核](analysis/CoBRA_Consensus_Causal_Integration_Audit.md)、[證據稽核](analysis/CoBRA_Stage5_Consensus_Evidence_Audit.md) 與 [程式更新日誌](analysis/程式更新日誌.md)。

### 小規模因果實驗

在已補齊來源的 Windows CPU 工作區，沿用上方建立獨立 `$probeRun` 的方式。Stage 4 的單 seed smoke 可用下列指令重跑。

```powershell
.\.causal-venv\Scripts\python.exe pymarl2_BC/src/run_causal_stage4.py --output "$probeRun/stage4-smoke.json" --seeds 67 --targets 1 3 5 --warmup 40 --k 0 --eval-episodes 1 --directional-returns
```

## 研究版本與長時間訓練

GitHub 保存程式、設定、seed、依賴、測試、可公開的實驗 manifest、精簡統計及研究報告。Checkpoint、Replay、Sacred、完整日誌、大型 JSON／Tensor 和原始高解析度圖表保存在本機獨立執行目錄或受控儲存空間。

開始前以 `git worktree add --detach <訓練目錄> <commit-SHA>` 建立固定版本的工作樹，或在獨立 clone 檢出同一 commit。Codex 在另一個工作樹或 clone 的功能分支修改。WSL 節點與 Bridge 共同使用 `/dev/shm/shared_sync`，因此在同一 WSL 執行環境一次只啟動一組使用該共享路徑的實驗。先確認舊執行已結束且資料已封存。

每次長訓練保存以下欄位，另記錄完整啟動指令與輸入雜湊。提交摘要前移除本機私人路徑。

```text
git_commit_sha
experiment_name
training_seed
config_path
attack_mode
malicious_count
defense_mode
t_max
python_version
torch_version
go_version
start_time
output_directory
checkpoint_hash
result_summary
```
