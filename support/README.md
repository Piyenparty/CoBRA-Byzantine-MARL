# 原始 CoBRA 程式的環境補齊

此目錄只增加環境、依賴與驗證工具，不改寫演算法，也不補造作者未提供的研究資料。
環境驗證包含短程 CPU 啟動測試；安裝與編譯完成不等於重現論文。

## 本機驗證與相容性修正

- WSL2 Ubuntu；Python 3.8.20、PyTorch 1.12.1+cpu、Go 1.20.14。
- Go 節點已成功編譯到 `support/runtime/build/DistSys`。
- `training_launcher.py` 修正 Sacred 0.7.5 的設定列印與 Python 3.8
  `pprint` 私有介面不相容問題；訓練和驗證入口皆使用此包裝器。
- 短程測試已完成一回合 200 步與評估，日誌出現 `Finished Training`。
  此測試未累積足夠批次執行學習更新，也未驗證多節點共識。

可重跑短程測試（在專案根目錄 PowerShell）：

```powershell
wsl -d Ubuntu -- bash support/run_training.sh t_max=0 batch_size_run=1 test_nepisode=1 use_cuda=False name=environment_smoke
```

正式啟動請使用本文下方的兩個入口。這些操作使用 WSL 內的 Go 與 Python。
原工作區已有 `runtime/`。從 Git clone 取得的工作區須另外建立下述
兩個環境，其中 Go 工具鏈、CPython 2.7 標頭與函式庫及 pkg-config
設定須提供給 `build_blockchain.sh`。現有安裝腳本以環境已建好為前提。
Windows CPU 因果測試請見[根目錄 README](../README.md)。

## 環境

- 使用電腦既有的 Ubuntu / WSL2。
- `runtime/py38`：Python 3.8 訓練與聚合環境。保留原碼使用的
  `collections.Mapping`、PyYAML 舊介面與 Sacred 版本。
- `runtime/go-py27`：Go 與 Python 2.7 編譯環境。
  原碼引用的 [go-python](https://github.com/sbinet/go-python) 只支援 CPython 2。
- CPU PyTorch 用於先補齊依賴；這不是已配置完成的 CUDA 訓練環境。
- Windows 根目錄的 `.venv` 是最初準備的 Python 3.11 環境，
  不適合作為未修改原碼的正式執行環境。

## 操作（在專案根目錄的 PowerShell）

```powershell
wsl -d Ubuntu -- bash support/install_python.sh
wsl -d Ubuntu -- bash support/build_blockchain.sh
wsl -d Ubuntu -- bash support/verify_linux.sh
python support/verify_sources.py
```

`install_python.sh` 假設 `runtime/py38` 已建立。
`build_blockchain.sh` 使用獨立的 `runtime/build/compatible.mod`，
不會修改原本 `biscotti/go.mod` 或 `go.sum`。
`source-baseline-sha256.json` 是撤回初期相容性修改後建立的來源檔案基準，
不是從遠端 Git 取得的原始 commit 證明。

## 尚不能用安裝套件代替的項目

- `BC_defense.py` 是有縮排問題的程式片段；保留原樣，主訓練流程未匯入它。
- README 中不存在的 SC2 / Football 設定與安裝腳本未補造。
  目前目標為已提供的 `stag_hunt`，不需下載 StarCraft II 遊戲。
  但原訓練入口無條件匯入 SMAC，所以仍需安裝 SMAC Python 套件。
- `creditcard` 分支引用的 `ML/code` 模組未提供；
  現有 `mnist` 命名的橋接路徑是讀取 PyMARL Q 值，不代表必須下載 MNIST。
- 聚合器與部分繪圖腳本使用作者的 `/mnt/c/Users/ipc/...` 路徑。
  `aggregator_launcher.py` 載入未修改的原始聚合器，只設定兩個 CSV
  日誌路徑到 `support/runtime/author-output`，再呼叫其原始 `main()`。
  `run_nodes.sh` 透過限定作用範圍的 `bin/python3` 啟動此包裝器。
  不替換任何聚合或防禦函式；繪圖腳本的輸出路徑尚未處理。
- `client.py` 只掃描 8 個代理的請求。現有設定為 8 個代理，
  不應在未取得相應版本或修正前宣稱支援 16 / 32 代理。
- `run_bc.sh` 包含廣泛的 `pkill` 與共享目錄清理；本次沒有執行。
- 原程式用 `os._exit` 結束，可能使 Sacred 的最終狀態未正常寫回。
  日後判讀訓練是否完成，需同時檢查日誌與輸出，不能只看狀態欄。

套件版本是為現有程式選擇的相容環境；作者完整實驗環境鎖檔、
正式結果、模型權重與未提供的分支內容，仍不能由此目錄推導出來。

## 正式啟動入口

啟動前從受控的本機儲存取用兩份 Go 參數，放至該次訓練工作樹的
`biscotti/DistSys/commitKey.json` 和 `biscotti/DistSys/pKeyG1.json`。
以本機作業系統權限限制讀取，並用 `git check-ignore` 確認兩檔均被忽略。
Go 程式目前從節點工作目錄讀取固定檔名。Bridge 與 Go 共用 WSL 的
`/dev/shm/shared_sync`，同一 WSL 環境需依序執行使用該路徑的實驗。

以下是啟動工具，不是已成功完成模擬的證明。須先完成編譯與檢查。
兩個終端機依序執行：

```powershell
wsl -d Ubuntu -- bash support/run_nodes.sh
wsl -d Ubuntu -- bash support/run_training.sh
```

保留原設定的 8 個代理與訓練步數。節點日誌在 `runtime/node-logs`；
訓練輸出仍由原碼寫到 `pymarl2_BC/results`。
`run_nodes.sh` 只停止它啟動的節點，不使用原腳本的廣泛 `pkill`。
