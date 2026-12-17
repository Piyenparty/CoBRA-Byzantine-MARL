# Stage 8B 指定研究分支複驗｜PARTIAL

研究基準 af080713f3d0e828133f293833fb1d07bc75a6b2，比 f2083d99 多一筆分析提交。Linux 隔離副本沒有連接 Windows／WSL 或 Conda。scratch-review 僅供審查，無 origin，不代表使用者本機狀態。GitHub 逐檔比對見 remote_blob_checks.json，未整合或覆寫未推送資料。

## 實測

- Python 3.12.16、torch 2.7.1+cpu、NumPy 1.26.4、sklearn 1.6.1。指定分支 32 項、Integration Kit 18 項測試通過。branch.log、kit.log 的 Freeze 和 Pilot 訊息來自測試夾具，不能列入實驗。
- Stage 7 protocol SHA256 為 99a0edcdb00f7617c8d814c864f0dfc03612fecbee596874b5adbe315eb32783。來源 29/30 相符。Bridge dba515520cfd1399506fa9dac46be4d19a79bba52b537552e44e1600a0dba2ea 符合。封存 Filter 5d1142039e9920a40855270600e0db42e10921b1b1d2ae08ac8da14c07b99d46，補診斷版 57eeeb18…，兩者都不符原版 74cdb2e7…，完整比對見 sources.json。Guard 正確拒絕。
- Stage 7 設定的 QMIX／Stag Hunt、8 人、6 動作、上限 200、40 暖身、Replay 8、Batch 2、單執行緒、Advanced 1 人、sgn、1.5、無雜訊。Seed 67／Agent 0 真實 Smoke 捕捉含規劃 15.511 秒。67、107、79 的 S1 Top-1 分別為 0、1、7，真實 first_update 檢查通過。更正先前開發分支文字誤植，107 的兩次 filter_checks.json 均記載 target 1。
- 封存與補診斷版本在三組相同輸入的七項回傳、safe reference、門檻相符，全部接受。另重跑歷史 Seed 173／攻擊者 1，兩版均拒絕 2、3，放過 1，safe 為 1、6，替換雜湊相同。候選檢查共用補充診斷。缺失原始 Filter，不能推論與之等價。
- 8 份歷史 JSON 去重 29 個訓練 Seed，另核對 12 份 CSV、協定與稽核資料，均符合 Stage 7 記載 SHA256，沒有額外訓練 Seed。未將 Evaluation、Checkpoint、Submission、排序亂數當作新訓練。本機未推送紀錄與完整歷史未核對。原 _reviewed_manifest 已實測拒絕 false。無正式 Stage 8B Frozen Protocol、新 Seed 或完整訓練。

## 歷史事件比較

重現 16/16 份計畫。historical_rows.csv 160 列和 paired.csv 與分支前次紀錄逐位元組一致。historical.csv 僅 S2_e1 的隨機期望命中數有小於 1e-15 的浮點差。分母為 16 筆惡意與 112 筆正常提交。

|策略|覆蓋|Top-1|Top-2|正常被稽核 K1／K2|平均候選數|
|---|---:|---:|---:|---:|---:|
|S0|11|10|11|6／21|6.5625|
|S1|16|14|16|2／16|8|
|S2_e1|16|14|16|2／16|7.0625|
|S2_e2|16|14|16|2／16|7.5625|
|S3|16|4|4|12／28|8|

S2_e1 相對 S0 配對命中率提高 25、31.25 個百分點，相對 S1 皆為零。同分按 ID 排序時，補齊池外前 k 名必含全域前 k 名，故 S2_e1 第一名及 S2_e2 前兩名與 S1 必相同。候選命中無法證明正式偵測改善。Seed 67 十個策略預算組合依序計時，15 次 first_update 含重複 Keep 共 6.486 秒。每格只量一次，未算共用準備，不推論跨 Seed 效率。

## 重現範圍

沿用 ../stage8b_20261215_f208_cpu/README.md 的隔離環境準備與指令，使用新輸出目錄。分開執行其中六個分支測試模組與 Kit 的 test_causal_stage8、test_causal_stage8b、test_causal_stage8b_pilot_mock。拒絕案例另使用開發分支 c7c4351a 的 analysis/stage8b_dev_20261217/rejection.py，需先有當次開發 run_stage8c_dev.py 產生的 dev/173.json。發布日誌已縮短暫存路徑。須先找回原始 Filter、在本機驗證工作樹和歷史來源，才能進行正式 Pilot。現階段不建議進入正式 Stage 9。
