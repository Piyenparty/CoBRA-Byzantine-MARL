# Stage 8B 短程驗證紀錄（2026-12-15）

**部分通過。未凍結正式 Protocol，未執行新 Seed Pilot，未驗收。**

研究分支 research/stage8-candidate-coverage 的 d312d6e66386be1e345abe3cbd86b2910fb632c7 為來源。GitHub 逐檔取得相關程式和歷史資料。獨立 Linux 工作區沒有使用者 Windows／WSL 工作樹，無法審查本機修改、未推送紀錄或完整 Seed 歷史。無長訓、無 Go 共識測試。

## 來源與相容性

Python 3.12.16、torch 2.5.1+cpu、numpy 2.3.5、sklearn 1.8.0、pygame 2.6.1。與 Stage 7 的 Python 3.11.5、torch 2.7.1+cpu、numpy 1.26.4、sklearn 1.6.1 有差異。

GitHub 的 learners/bc_bridge.py 與 biscotti/DistSys/our_defense_aggregator.py 均回傳 404。從使用者 CoBRA-main.7z（SHA256 247c849e2181e21602d23d9722a0b74cd59c59ef8fa6652267990c517bec3632）取用這兩檔。Bridge 與 Stage 7 protocol 的 SHA256 相同。早期測試曾暫時延後 import，最終測試前已恢復原始 nq_learner.py。離線 capture 未呼叫鏈上服務。

第一次進入真實 capture 後缺少 filter。舊 filter 無 diagnostics 參數。instrument.py 在獨立副本產生 .observed 檔，僅在決策完成後輸出診斷，未改分群、閾值或回傳決策。測試時以 .observed 作為該副本的 filter。SHA256 為 57eeeb18b6250b0f29a3c274101889950bb4f21c77b1097403b4806f746cdd6b，與 Stage 7 的 74cdb2e77fc22b4edad22447211cb5dcff5fc9606ef905a945f8819515a23510 不同。診斷欄位按公開事件結構補足，未證明跨版本等價。未上傳第三方檔案。

## 驗證與重跑

在上述副本的 pymarl2_BC/src 執行 python -m unittest discover -v。分支 27 項通過（Stage 5/6/7 各 6/7/4，8B 共 10）。另由 CoBRA_Stage8B_Integration_Kit.zip（SHA256 453f17cbdfbe38b76ccc8a1fd959ecf829bbafe9bfe71b987286b8410f177556）補入缺少的 test_causal_stage8*.py、run_causal_stage8*.py、run_stage8b_new_pilot.py 及根目錄 data 測資，保留分支核心，合計 45/45。tests.log 保留至 unittest 結論，Mock 輸出不計實驗。

同一 src 目錄執行 python run_stage8b_integrated.py smoke --seed 67 --agent-id 0 --output-dir NEW_DIR。CPU 單執行緒，Stag Hunt 8 agents、6 actions、QMIX warmup 40、Replay 8、batch 2，於提交時啟用 Advanced Attack。真實 capture 和規劃通過，10.899 秒。HDBSCAN 接受全部 8 人。smoke.json 為原始結果，smoke.log 省略工作路徑與 tensor 效能警告。

以下兩個腳本從根目錄以 PYTHONPATH=pymarl2_BC/src 執行，請將腳本與 smoke.json 複製到全新輸出目錄，避免覆寫。勿以 Python -O 執行。

- timing.py 重跑同一開發事件，核對提交與決策雜湊及各組選擇。按 K=1,2 和固定策略順序逐次執行 Stage 5 first_update，合計 15 次，含 Keep、Replace、重複 Keep 與一致性檢查。cost.csv 僅含 Tier 1 牆鐘秒數，不含共用 capture 與規劃。每格一次，無法據此排序成本或代表完整訓練。
- replay.py 驗證 Stage 7 協定雜湊，先規劃再讀取 seed_agent_mapping。原始事件 SHA256 03ee3eea1dbcbf287f11580fcfb024d56502738e0a614f9a971a336e689732c5。16 個訓練種子各一提交，每筆 1 惡意、7 正常。historical.csv 的 covered 與 hit 分母為 16，正常候選與正常入選分母為 112。S2_e1 與 S1 命中相同，正常候選少 15 筆，實際正常入選數未減少。結果無法證明分類 Recall、FPR、因果增益或 Return 改善。

seeds.json 依 results 下 causal_probe、warmup40、stage2–4 JSON、Stage 5–7 events 及歷史報告核對，共 29 個已知種子。未納入評估 episode seed。仍需核對本機歷史與原版 filter、在指定環境重驗後才能凍結協定並使用全新種子。
