# 重現八節點提交後驗證

基準為 `86c9c19e637e283c67b79564dc965890c4262738`。在具有原始 Go 樹、相容模組、受信任本地 Checkpoint、Replay 與完整封存資料的工作區執行。資料來源及準備方式見 [正式模式接入報告](../native_consensus/README.md) 與 [盲測協定](../08-blind-mixed/PROTOCOL.md)。下列路徑仿照實測工作區，若在 Git checkout 中執行，將 `native` 改為 `analysis/stage8_simulation_rounds/native_consensus`，`worker` 改為同一目錄層級的 `consensus_pilot/replay_worker.py`。每次給新的輸出位置。
    
```bash
source cobra_toolchain/activate.sh
scripts=analysis/stage8_simulation_rounds/postcommit_20261221
native=stage8_native_consensus
worker=stage8_consensus_pilot/replay_worker.py
output="$(mktemp -d)"
v/bin/python "$scripts/run.py" --native "$native" --source cobra_toolchain/source \
  --stage stage8_blind --bank bank --worker "$worker" --out "$output/live"
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 SDL_VIDEODRIVER=dummy \
  v/bin/python "$scripts/reference_check.py" --stage stage8_blind --bank bank \
  --worker "$worker" --schedule "$output/live/schedule.json" --output "$output/reference"
v/bin/python "$scripts/build_stats_control.py" "$worker" "$output/stats_worker"
v/bin/python "$scripts/run.py" --first-seed-only --native "$native" --source cobra_toolchain/source \
  --stage stage8_blind --bank bank --worker "$output/stats_worker/replay_worker.py" --out "$output/control"
v/bin/python "$scripts/score.py" --live "$output/live" --stage stage8_blind \
  --reference "$output/reference" --out "$output/results"
v/bin/python "$scripts/pair.py" --live "$output/live" --control "$output/control" \
  --stage stage8_blind --reference "$output/reference" --out "$output/results/control_pairs.csv"
v/bin/python "$scripts/receipts.py" --live "$output/live" --control "$output/control" \
  --out "$output/results/ledgers.json.gz"
```

## 實驗設定與讀表方式

- 三條八節點測試鏈，各寫入六塊。每條鏈依序重播兩份訓練 Seed 的 Checkpoint。每個 Seed 在既有盲測檔中，依原事件編號取各情境最早一筆，再按原順序回放。episode 10000 起是測試信箱的輪次識別碼。跨 Seed 的帳本序列用於驗證連續提交，沒有把前一輪輸出回饋下一個 Checkpoint。
- 50k Checkpoint，驗證 bank 1410000，固定近遠各四集。每輪八筆提交，預期效益前二。原始 ANA 使用 γ=1.5，低強度使用 γ=0.5；無攻擊為 G0。只使用先前開發資料鎖定的 5% 目標門檻，實測誤處置比例另行計算。
- 正式投票與提交程式使用既有 native overlay。每節點本機重做同一回放。每塊以 RPC 讀八個 head，比對完整 Q_tot，並從八份持久化狀態核對完整票證、處置、前一塊雜湊及各節點回放 PID。最後停止所有節點、移開 manifest、重啟並比對完整歷史與鏈頭。這是同機 loopback、固定委員與固定提案者的封存回放。
- 匹配對照額外在一條八節點鏈回放編號最小 Seed 的三輪。兩套都算出 ΔLoss、選同兩人，純統計版只用原有 stats 模型與其對應的 5% 開發門檻判定候選。原版 Filter 的既有修正一律保留。其他十五輪的純統計處置只在離線配對重建。比較包含分類模型與各自預先校準的門檻。
- `agents.csv` 的 `original_replaced` 為原 Filter 的處置。 `stat_top2_replaced` 為原 Filter 修正或效益前二候選的 stats 告警。 `final_replaced` 為原 Filter 修正或效益前二候選的融合告警。對原本放行者，`digest_changed_from_original` 用實際入塊的處置摘要核對與原策略的差異。 `relative_distance_alert` 與 `gain_alert` 則是提交級告警，含未入選者，與入塊處置分開計算。標籤僅在事後比對使用。
- `rounds.csv` 記錄每塊的八節點核對、hash、Q_tot 摘要與觸發到讀回耗時。三鏈並行且有其他回放工作，耗時僅作運作記錄。`nodes.csv` 為重驗 PID 與簽票記錄。`control_pairs.csv` 比對相同輸入在兩種共識處置規則下產生的實際區塊。判斷實質差異請看處置及 Q_tot；兩鏈的決策版本與證據本身就不同。
- 實測環境為 Linux amd64、Go 1.27.5、Python 3.12.16、PyTorch 2.7.1+cpu、NumPy 1.26.4、pandas 2.2.3、scikit-learn 1.6.1。未進行新訓練。節點私鑰為本次臨時生成，結束時刪除。
