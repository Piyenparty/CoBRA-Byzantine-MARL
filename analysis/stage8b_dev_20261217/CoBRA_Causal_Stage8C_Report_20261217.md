# Stage 8C｜PARTIAL，僅開發驗證

正式新 Seed 0，沒有 Frozen Protocol。開發版 c321da647d17150719b17ae89a5dc1abe65cea86 在分析目錄重用 _capture、scan、plan_event、build_plans 與 first_update，未動正式 Runner。開發執行在推送前啟動，程式雜湊另存。未消耗正式 50–60 分鐘批次。

## 全員受控干預

沿用 Stage 7 全部 16 個歷史 Seed 與攻擊者分配，0–7 各兩次。每個 Seed 一次 Capture，8 人全稽核，128 筆中有 16 筆惡意、112 筆正常。各執行 detach_target Keep、Replace、重複 Keep，共 384 次更新。原始接受集合排除本人後取逐座標中位數。128/128 筆來源、參考值、非目標切片、快照、Optimizer、Replay、亂數、TD Target 與 No-op 檢查通過，沒有失敗或剔除。此計數不含三筆 Smoke。

新捕捉與原 Stage 7 的 submission hash 相符 0/16。無法將差異單獨歸因於 Python 或 Filter。S3 依 Seed 和 submission ID 加鹽，所以新舊排名會不同。未混用兩批事件。

## 成本與重跑

實測 16 次事件合計 237.87 秒，平均 14.87 秒，含額外驗證。準備平均 10.95 秒，Capture 34.83 ms，HDBSCAN 4.19 ms，規劃 0.091 ms。每人另計 Reference 0.54 ms、統計 0.69 ms，Keep／Replace／No-op 更新各平均 132／130／133 ms，含分支和檢查的 Tier 1 平均 455 ms。單次全員 Mixer 敏感度平均 4.34 ms。32 筆推論平均 LR 1.31 ms、RF 8.05 ms。分項有重疊，勿重複加總。未實測線上端到端。

重跑請在空白研究副本，依前次 stage8b_20261215_f208_cpu/README.md 準備環境與歷史檔。封存 Filter 另存 .py.archive，僅在隔離副本使用 stage8b_20261215_cpu/instrument.py 產生的 .py.observed 作開發 Filter。不可拿它做正式 Freeze。從根目錄設定 PYTHONPATH=pymarl2_BC/src，將本目錄的 .py 複製到全新目錄 OUT，依序以 python 執行 OUT/test_dev.py、OUT/run_stage8c_dev.py、OUT/rejection.py、OUT/classify_dev.py、OUT/validate.py、OUT/plots.py。保留 assertions。先前 check.py、compare_filters.py 的用法見舊 README。

開發 Runner 有逐 Seed 原子存檔、程式雜湊檢核、ETA、錯誤紀錄、停止訊號與續跑。尚未實作跨重啟累計的硬時限、正式新 Seed 抽樣及完整凍結流程。不得直接用此開發版作獨立研究。
