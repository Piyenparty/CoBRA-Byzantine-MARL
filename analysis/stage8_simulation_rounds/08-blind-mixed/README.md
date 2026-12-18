# Stage 8｜混合順序的留出 Seed 評估

PROTOCOL.md 與 LOCK.json 在評估前推送。來源為前輪 Stage 8 離線 Checkpoint Bank 與 07-hybrid-audit-selection 的鎖定門檻。6 個 Seed 每個乾淨訓練到約 50k，固定快照在混合順序評估。每套驗證為固定近遠各四集。raw/ 內每一提交事件只對應一個情境。模型對照及融合都使用同一事件，實驗可以共用干預計算。攻擊標籤只使用於模擬注入及事後評分。

metrics.csv 的 seed=0 表示各套驗證組內加總。cap 是訓練及校準目標，fpr 是測試實測。mixed 為全部情境混合，weak、original、clean 各自報告。paired.csv 的 gain_only／baseline_only 分別為只有效益前二融合／只有比較基準告警的筆數，label=1 是惡意提交，label=0 是正常提交。stats 是同一開發資料擬合的統計特徵告警消融。此組若沿用效益前二的候選名單，最終告警結果不受名單影響，無需執行任何 Keep／Replace。checkpoint_manifest.csv 保存模型、最初最佳化器、步數及 SHA256。驗證集及 Replay 種子見 raw/。

## 重跑與重算

重算只需解壓本包並安裝 reference/requirements.txt。執行 python code/evaluate_blind.py。完整重跑需先解壓可信的 Stage8_Checkpoint_Bank.zip 並將 STAGE8_BANK 指向該目錄。使用完全相容的 CPU PyTorch，移出既有快照或回放結果到新資料夾後再重跑。模型權重僅從可信私人來源載入。

從成果目錄設定環境如下，再逐 Seed 呼叫 train.py。此動作只在要重訓時必要。

    project="$(pwd)"
    runtime="$STAGE8_BANK/runtime"
    export PYTHONPATH="$project/reference:$project/code:$runtime/pymarl2_BC/src:$STAGE8_BANK/code"
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 SDL_VIDEODRIVER=dummy
    mkdir -p "$project/snapshots" "$project/logs" "$project/raw"
    cd "$runtime"
    for seed in 93401 93403 93407 93409 93411 93413; do
      python "$project/code/train.py" "$seed" "$project/snapshots"
    done
    cd "$project"
    bash code/run_replay.sh
    python code/evaluate_blind.py

若重算鎖定門檻，freeze.py 需可匯入上一輪 Stage8_HybridSelection 的 code/analyze.py，並用該輪 STAGE8_STRATIFIED 與 STAGE8_SELECTOR 的原開發資料。LOCK.json 與前一輪 5%／7.5% 鎖定檔直接隨包提供。本輪沿用研究 Filter，Stage 7 正式凍結來源仍待確認。
