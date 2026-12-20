# CoBRA 原版 DistSys 實機路徑驗證

上一輪 [八節點 Go 整合測試](../go_integration/README.md) 在測試入口驗證 Stage 8 的委員重驗。本輪從學姊原版 `DistSys.main()` 啟動，追查原版的 Q_tot 確認、帳本提交與重啟。研究基準為 `d04d208d6903da2579008d44ed36089d3226db8a`。本輪未將 Stage 8 的測試入口接入原版正式路徑。

## 執行條件

- 使用 `CoBRA-main_原始版.zip`，以上一輪相容的 Go 依賴建置。保留原啟動腳本的八節點、`mnist`、`-c=0`、`-np=false` 與其他預設參數。正式入口仍為 `main()`。測試腳本只綁定 IPv4 loopback，將共享信箱指向獨立目錄。
- 在本輪複本加入帳本觀測，僅記錄初始化、原生新增、替換與對等節點同步後的高度、迭代與資料摘要。保持訓練、角色抽選、票數門檻、共識處理及聚合函式。原始檔、正式分支與部署環境沒有改動。
- 預設先用封存金鑰。八個節點都進入 PyMARL Bridge 初始化並讀到 153,600 個特徵，接著在 `extractCommitmentKey` 回報 `bn256.G2: malformed point` 後結束，沒有開始監聽。因此另外使用原程式金鑰產生函式建立本輪專用資料，再以相同的原生載入流程啟動。這項成功條件只適用於隔離執行。
- 使用 Seed 93401 的封存事件 4，先以封存 SHA 與 Replay 摘要核對來源，再對相同 Q-value、原始 HDBSCAN 處置、Replay 動作和 state 執行現有 QMIX Mixer。輸出張量為 `[2, 200, 1]`，共 400 個值。以封存 Python `BlockchainBridge.submit_qtot` 原樣寫入提案檔，並核對寫出的 400 個值和形狀。
- 此次為單一訓練 Seed 的短回放。完整線上訓練和 Stage 8 委員重驗的正式啟動均為獨立待驗工作。

## 原版程式路徑

| 項目 | 唯讀追查 |
| --- | --- |
| Python 到 Q_tot 票決 | `learners/nq_learner.py` 呼叫 Mixer 後，`learners/bc_bridge.py` 的 `submit_qtot` 寫入包含 episode、Q_tot 與 shape 的檔。Go `aggPBFTWatcher` 載入後，`processAggVote` 收票，確認檔由 `writeQtotConsensus` 寫出。 |
| 正式區塊資料 | `DistSys/honest.go` 的 `createBlock`／`createBlockSecAgg` 分別從鏈上上一個權重、更新和安全聚合結果產生 `GlobalW`，進入 `Blockchain.AddBlock`。接收端在原有提交路徑上呼叫 `AddBlockMsg`。已查的原版路徑中，Q_tot 票決不參與這個區塊內容的構造。 |
| 帳本重建 | `initializeData` 新建創世帳本，開機後 `callRegisterPeerRPC` 可用存活節點提供的帳本更新本機。 |
| PBFT 機制 | 對照 [Castro 與 Liskov，OSDI 1999，§4](https://static.usenix.org/publications/library/proceedings/osdi99/full_papers/castro/castro_html/node4.html)。在已查的 Q_tot 及正式區塊票決路徑中，沒有找到完整的 pre-prepare、prepare、commit 階段及 view change。門檻達成與節點停止後仍可收到確認，可以作為運作觀測，無法用來證明完整拜占庭安全性或活性。 |

## 實測結果

| 情境 | 觀測 |
| --- | --- |
| 使用本輪專用金鑰啟動 | 8/8 監聽、完成 peer bootstrap 並進入第 0 輪。 |
| 真實 QMIX 的 Q_tot 提案 | Python 檔案內 400 個值及形狀與 Mixer 輸出完全相同。八個節點均確認 episode 401。Go 的確認檔只有 `episode` 欄位。 |
| 停止節點 6 與 7，之後恢復 | 只剩六個程序時，6/6 確認 episode 402。兩個程序重開並重新註冊後，8/8 確認 episode 403。三次都使用同一個真實 Mixer 結果，改用不同 episode 編號以分開檢查票決。 |
| 原生區塊生成與提交 | 8/8 帳本從高度 0 到 1，區塊雜湊一致。這次寫入的是原版計時流程生成的空區塊，`Deltas` 數量為 0，`GlobalW` 是 153,600 個零。因此區塊內容與收到確認的 400 個非零 QMIX 聚合值不一致。 |
| 單節點重啟 | 節點 7 先產生創世帳本，再從存活同儕同步回高度 1，區塊雜湊與重啟前一致。 |
| 全節點重啟 | 沿用同一次測試的目錄與金鑰，清理暫存信箱後重開八個節點。8/8 回到高度 0，沒有還原高度 1 的區塊。 |

完整觀測見 [RESULTS.json](RESULTS.json) 與 [ARCHIVED_KEYS_STARTUP.json](ARCHIVED_KEYS_STARTUP.json)。兩個節點停止的測試只涵蓋 Q_tot 確認的可用性。正式區塊提交是在節點恢復為八個之後觀測到，這次未取得帶有非空更新的正式原版區塊。基準程式追查與實測結果均支持同一個限制：若 Stage 8 的論文主張要延伸到正式共識，還需要讓委員核驗的 QMIX 輸出與真正提交的區塊內容連結。

## 重跑

從受控的原始碼與封存權重目錄執行。相容的 Go／舊 Python Bridge 建置環境及 Python 3.12 CPU 回放環境沿用前次設定。環境必須可在 loopback 綁定埠 8000–8007，並且 `/dev/shm/shared_sync` 尚未被任何程序使用。

```bash
source cobra_toolchain/activate.sh
NATIVE_TEST=analysis/stage8_simulation_rounds/dist_validation
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 SDL_VIDEODRIVER=dummy \
  v/bin/python "$NATIVE_TEST/capture_qmix.py" --stage stage8_blind --bank bank \
  --output /tmp/cobra-native-qmix.json
v/bin/python "$NATIVE_TEST/run_native.py" --archive /path/to/original.zip \
  --compat cobra_toolchain/source --input /tmp/cobra-native-qmix.json \
  --output /tmp/cobra-dist-native-first-run
v/bin/python "$NATIVE_TEST/run_native.py" --archive /path/to/original.zip \
  --compat cobra_toolchain/source --input /tmp/cobra-native-qmix.json \
  --output /tmp/cobra-dist-native-local-keys --fresh-local-keys
```

原始 Go／Python 來源、私密金鑰、Checkpoint、Replay 及原始張量只留在受控環境。提交內容包含測試工具、精簡報告及可供比較的觀測資料。
