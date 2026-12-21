# 重現與驗收

以父版本 `60bcf4a8292c7ef1a4b73ff5c496f38691256cc4` 的八節點測試架構為基礎。Go/Python 原始碼、工作區依賴及完整受信任的回放材料需求見[基準環境](../postcommit_20261221/REPRODUCE.md)。執行時使用原生 Stage 8 模式，指向本目錄的 replay_worker.py。相對於[舊回放 worker](../consensus_pilot/replay_worker.py) 的決策差異另以 [worker.patch](worker.patch) 展示。

在持有封存材料的工作區中執行。下列變數 `src` 指向此 Git checkout 的研究目錄。工作區需含 `stage8_blind` 完整 raw 檔及六個可信的快照、`bank`、`v`、Go 工具鏈與原版 Go 程式。測試使用 Linux、Go 1.27.5、Python 3.12、PyTorch 2.7.1+cpu，見基準環境。輸出目錄每次新建。

```bash
source cobra_toolchain/activate.sh
src=analysis/stage8_simulation_rounds
v2="$src/distance_causal_v2"
h="$src/postcommit_20261221"
native="$src/native_consensus"
out="$(mktemp -d)"
v/bin/python "$v2/test_policy.py" -v
v/bin/python "$v2/calibrate.py" stage8_blind "$out/RULE.json"
cmp "$v2/RULE.json" "$out/RULE.json"
v/bin/python "$h/run.py" --native "$native" --source cobra_toolchain/source --stage stage8_blind --bank bank --worker "$v2/replay_worker.py" --out "$out/live"
v/bin/python "$v2/make_control.py" "$out/guard_worker"
v/bin/python "$h/run.py" --first-seed-only --native "$native" --source cobra_toolchain/source --stage stage8_blind --bank bank --worker "$out/guard_worker/replay_worker.py" --out "$out/guard"
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 SDL_VIDEODRIVER=dummy v/bin/python "$h/reference_check.py" --stage stage8_blind --bank bank --worker "$v2/replay_worker.py" --schedule "$out/live/schedule.json" --output "$out/reference"
v/bin/python "$v2/evaluate_archive.py" stage8_blind "$out/archive.csv"
v/bin/python "$v2/verify_ledgers.py" --live "$out/live" --guard "$out/guard" --reference "$out/reference" --previous "$h" --harness "$h" --archive "$out/archive.csv" --out "$out/results"
```

**規則鎖定。** 只讀取舊開發資料 dev.csv（127、131、137），逐訓練 Seed 留一折產生分數。將 132 筆正常提交的 5% 向下取整得到 6 筆額度，原 Filter 已修正者優先計入。剩餘額度按 2:1 分給第一名距離與正向 ΔLoss 補判，比例為本輪事前工程選擇。第二門檻僅用第一規則未處置的正常候選校準，不因測試結果改門檻。匹配純統計補判在同一批剩餘候選上適用同一開發誤報額度，但沒有正 ΔLoss 條件。原始 dev 表以 random 欄作為損失差訓練特徵，評估使用已凍結的固定八集 bank 1410000。這次沒有建立新 Seed 的獨立銀行來驗證校準能否跨條件維持。

**共識與回放。** 每鏈固定八個成員與提案者，簽票門檻六；這次成員全部在線。實作與先前相同，每名節點以本機 worker 產生完整有效提案內容，精確比對後才簽票；以簽票與提交綁定的決策版本包含政策原始碼、worker、校準檔及原始 lock 的摘要。觸發器用預先指定的封存事件，實驗情境用於重建輸入。worker 也會與已封存的候選及兩路驗證結果做研究用一致性檢查。這個模式尚未用於即時 Learner 或公網。

**驗收。** 對每塊以八份狀態與 RPC 讀回核對處置、Q_tot 與前塊連結。校驗獨立的 worker 重播、舊帳本、離線逐筆推論、票證全部簽章，以及拿掉 manifest 後重啟的完整帳本。另用同一 Seed 的三個事件關閉反事實補判上鏈（將該分支門檻提高到機率不可能超過的 1，仍做兩次稽核），用來隔離此規則對處置和聚合張量的影響。測試網路識別碼與臨時公鑰在每次新執行時產生，跨次重現應核對事件、規則、處置與 Q_tot。
