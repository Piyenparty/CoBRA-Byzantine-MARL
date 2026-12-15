# Stage 8B 研究分支驗證紀錄（2026-12-15）

**PARTIAL。未建立 Stage 8B 正式 Protocol，未啟動新 Seed Pilot，不建議進入 Stage 9。**

使用 GitHub 研究分支 research/stage8-candidate-coverage 的 f2083d996bc7b4ee56444c4d8da1d01126d9e3b3。獨立 Linux 工作區只有先前取得的研究檔案，沒有 Windows／WSL 工作樹或完整 Git clone。以 3452c7b 到 f2083d9 的 GitHub 差異更新隔離副本的 Runner 與來源檢查測試，補取兩個繪圖模組，重新抓取歷史資料。無法核對本機工作樹或未推送成果。未改核心或放寬驗證。

## 來源與執行

- setup.log 記錄隔離環境安裝。Python 3.11.5、PyTorch 2.7.1+cpu、NumPy 1.26.4、scikit-learn 1.6.1 與 Stage 7 紀錄相同，OS、硬體及其他依賴未證明一致。
- Stage 7 protocol SHA256 99a0edcdb00f7617c8d814c864f0dfc03612fecbee596874b5adbe315eb32783。30 個來源檔案有 29 個完全符合，含 Bridge。缺少原始 Filter，詳見 sources.json 及 replay.log。舊版來自 CoBRA-main.7z，補診斷版來自前次 CPU 工作副本，產生方式見 ../stage8b_20261215_cpu/instrument.py。兩者均未達 Stage 7 雜湊。實際呼叫 _source_hashes() 被拒，未繞過。
- 分支測試 32/32，另含 Integration Kit 的 18 項共 50/50。branch.log 和 tests.log 有重疊，閘門和 Mock 產生的成功訊息僅為單元測試。
- 真實 smoke 採 Seed 67、Agent 0，Stag Hunt、8 agents、6 actions、QMIX 暖身 40、Replay 8、batch 2、Advanced Attack、單執行緒 CPU。捕捉與規劃 14.173 秒，全部接受。提交與前次 CPU 環境的 de574d… 不同，不合併兩次結果。
- compare_filters.py 針對三個歷史開發／驗證 Seed 67、107、79，分別將同一 Q 輸入交給兩版 Filter。全部七項回傳值及 safe reference、群集大小門檻一致。三筆都接受所有 Agent，無拒絕案例。S1 Top-1 各執行一次真實 first_update，正確性檢查通過。comparison.log 為首次報表程式錯誤，修正 tuple 解包後從頭重跑，見 controlled.log、filter_checks.json。
- 107 與 Stage 6 保存事件相比，Labels、Accepted、Rejected、Safe Reference、A/B 排序一致，提交與決策雜湊不同。緊密度門檻從 2.8207310903171967 變為 2.8207307703906714，偏離門檻從 10.665404589704657 變為 10.665402891023305。輸入已不同，無法單獨歸因於 Filter。未取得同輸入的 Stage 7 原版實作。
- seed_review.json 列出 8 份 GitHub 原始資料與 SHA256，去重 29 個 Training Seeds。本機未推送資料未查，旗標為 false。

## 歷史重算與成本

Stage 7 Full JSON 的 16 份完整 audit_plan 重算相符，五策略各兩個預算共 160 列。historical_rows.csv、historical.csv、paired.csv 分別列出逐筆結果、彙總及配對差異。S2_e1 相較 S0 的 Top-1／2 命中率增加 25／31.25 個百分點，與 S1 均相同。平均候選數 7.0625 對 8，正常入選數與 S1 相同。共同規劃時間見 replay.log。這是歷史重算，沒有新種子或分類增益證據。

cost.csv 是 Seed 67 再次核對提交與決策後按固定順序執行的 15 次 first_update，含重複 Keep 及檢查，不含共用準備。每格僅量一次，不據此排序效能。離線模式未驗證 Go 共識。

## 重跑

使用獨立副本和新輸出目錄，從研究根目錄設定 PYTHONPATH=pymarl2_BC/src。將本目錄三支 Python 工具複製至空目錄 OUT，不要帶入舊輸出，保留 assertions。compare_filters.py 的引數為可信的舊版 Filter 路徑。

```bash
python -m unittest -v test_causal_stage5 test_causal_stage6 test_causal_stage7 test_stage8b_frozen_source_guard test_stage8b_integrated_offline test_stage8b_integration_partial
python -m unittest discover -s pymarl2_BC/src -v
python pymarl2_BC/src/run_stage8b_integrated.py smoke --seed 67 --agent-id 0 --output-dir OUT/smoke
python OUT/compare_filters.py biscotti/DistSys/our_defense_aggregator.py.archive
python OUT/check.py
python OUT/smoke_cost.py
```

完整 50 項需另有先前 Integration Kit 的補充測試與測資。check.py 專供此歷史資料集及來源盤點，未包含凍結或新種子訓練。日誌工作區前綴已縮短。
