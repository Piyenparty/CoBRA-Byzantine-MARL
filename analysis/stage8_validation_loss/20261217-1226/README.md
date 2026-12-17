# Stage 8 驗證損失實驗｜PARTIAL

**在 16 個已用過的 Training Seeds 上，主模型沒有提高 Recall，誤報淨增一筆。** 此處為隔離 Linux 的真實 QMIX 單步稽核與歷史折外分析。未執行正式新 Seed、長期訓練、線上防禦或共識驗證。

## 證據範圍

研究基準 3df1bae5，程式 bba6e10b0e8e4ab7f137afc04d91bd14ac84942d。使用現存 scratch-review 副本另行隔離，非 Windows／WSL。本地 Git 僅為審查快照，與遠端提交歷史不同。11 份關鍵檔案 Git blob 與對應分支一致，見 provenance.json。實驗後版本保存同一份 audit.py，events.json 的 version 為其執行雜湊。分析與驗證腳本完成後重跑，unlabeled、decisions、metrics、paired 四表逐位元組一致。

- 原 Stage 7 規範核對 29/30。六個既有遠端分支在指定 Filter 路徑均回傳找不到。封存 5d114203… 及本次診斷版 57eeeb18… 均不符 74cdb2e7…，來源 Guard 確實拒絕。見 sources.json。無完整本機 Git 歷史與未推送紀錄，8 份來源可識別 29 個歷史訓練 Seed。正式新 Seed Pilot 0/4，正式批次 0/128。未改寫 Guard。
- 既有分支 32 項、Integration Kit 18 項（含兩項 mock）、新增 10 項測試通過。原始歷史事件回算 16 個計畫、160 列，見 historical_rows.csv。原入口 Seed 67 真實 capture smoke 通過。測試摘要見 tests.txt。查驗案例包含身分替換與梯度、遮罩、門檻並列及回退。排序次序測試是張量層級，未驗證所有完整分支逆序執行。
- 額外用同一開發 Seed 67、相同 snapshot 來源跑四條件，各稽核八人。G0 不注入，G1–G3 僅 Agent 0 有改動。四次 Training Batch 與共同評估雜湊一致。半徑 0.5、1、1.5 時最大絕對 Q 改變 0.309、0.450、0.528，S1 排名第 8、5、1。只有一次獨立訓練來源，無法估計強度趨勢，未納入分類。
- 以舊 16 Seeds 重捕 G3，每人 3 路，128 筆與開發分支 features_labeled.csv 共同 33 欄完全一致。連同四個條件 smoke 共 20 個事件、160 筆完成稽核、480 次分支更新。新捕捉與原 Stage 7 事件分開計算。四個獨立程序各用單執行緒，分項耗時不可視為部署延遲。

## 方法

參考 [Fang et al. §5](https://www.usenix.org/system/files/sec20-fang.pdf) 對納入與排除更新的驗證損失比較，以及 [Triantafyllou et al. §3](https://proceedings.mlr.press/v235/triantafyllou24a.html) 的反事實歸因。此處用排除自身的 accepted 逐座標中位數做替換，未估計完整 cf-ASE。參考集合可能受污染。

Stag Hunt、QMIX、8 人 6 動作、200 步上限、40 暖身、Replay 8、Batch 2、Advanced sgn 無噪音。實作沿用 first_update，Keep 和 Replace 對被稽核提交都切斷該輸入的梯度。梯度在裁剪前記錄，缺梯度補零，參數取更新後全向量。B2 沿用開發版完整切片。四個 holdout 由更新前 snapshot 以 seed+20000 至 +20003 獨立生成，不注入攻擊。每集 ID、batch、target、mask 雜湊與有效步數見 events.json。共同 online 網路依可用動作決定 greedy action，target 網路及 Mixer 建立固定 TD-λ 目標。每分支重設 RNN，按同一軌跡記錄的動作推論，合併有效步計算 0.5 × TD error²。每次重複 Keep 的分集損失相符。

## S1 Top-2 結果

沿用歷史四折，每折依 Seed 分 8 訓練、4 校正、4 測試。訓練全員，各折以 28 筆正常校正樣本設定 5% 目標，最多允許 1 筆 FP。未入選固定 A，剩餘額度校正入選者。B9 亦只對入選者切換。各列分母 16 惡意、112 正常。

|方法|LR TP / FP|LR Recall / FPR|RF TP / FP|RF Recall / FPR|
|---|---|---|---|---|
|B0 診斷 Filter|0 / 2|0% / 1.79%|0 / 2|0% / 1.79%|
|A 統計|16 / 14|100% / 12.50%|13 / 9|81.25% / 8.04%|
|B 加梯度與參數差|16 / 16|100% / 14.29%|14 / 12|87.50% / 10.71%|
|C 加有號驗證損失差|16 / 16|100% / 14.29%|16 / 12|100% / 10.71%|
|D 全部|16 / 15|100% / 13.39%|16 / 10|100% / 8.93%|
|B9 加 Mixer 敏感度|16 / 14|100% / 12.50%|14 / 12|87.50% / 10.71%|

- LR 的 D−A Recall 差 0，FPR 差 +0.89 個百分點，95% 配對區間約 −1.79 到 +3.59。修正 Seed 197 Agent 5，新增 167 Agent 4、199 Agent 1 兩筆誤報。D 相較 B 少一筆誤報。RF 的 D 比 A 多抓三筆，誤報多一筆。沒有證明 5% FPR 下改善。2000 次 Seed 配對重抽只描述既有折外預測變動，未重訓。descriptive_roc.csv 合併跨折全員分數，尺度可能不一致，不能用於決定部署門檻。
- S1 與 S2_e1 Top-2 均抓到 16/16 個稽核對象，S0 為 11/16。LR 的 A 有 8 個誤報在 S1 Top-2 之外，鎖定回退後即使入選者完全正確，這批資料的整體 FPR 仍至少為 8/112 = 7.14%。這是凍結該批 A 判定後的限制。應另行預註冊比較校正方式，不能在本測試集調門檻。
- 惡意組只有 1/16 的 Keep − Replace 為正，正常組 68/112 為正。中位數分別約 −0.000196、+0.000013。多數惡意提交在單步後反而得到較小的固定目標誤差。這否定以正號直接判惡的簡化做法。無法據此推斷長期效益或意圖。
- S1 Top-2 共 32 次，Keep+Replace 更新加總 10.05 秒，兩次驗證推論 6.73 秒。全員各為 39.09、26.99 秒。A 無額外稽核，B 僅需更新，C/D 另需驗證，以上為離線分項估計，不含準備、holdout 收集、分類及 Repeat Keep。比較見 candidates.csv、cost.csv、events.json、timing.csv。

![歷史結果](diagnostics.png)

## 重現及未完成工作

在已有相同來源與依賴的隔離副本根目錄執行。需先備妥未隨本次發布的 Bridge、診斷 Filter、歷史檔及環境，對照 sources.json。原始封存資料的診斷工具見 analysis/stage8b_20261215_cpu/instrument.py，僅供開發。不得用診斷版宣告通過正式驗收。

```bash
export PYTHONPATH="$PWD/pymarl2_BC/src"
p=analysis/stage8_validation_loss/20261217-1226
out=local-runs/vl-repeat-$(date +%Y%m%d-%H%M%S)
mkdir -p "$out"
python -m unittest -v test_causal_stage5 test_causal_stage6 test_causal_stage7 test_stage8b_frozen_source_guard test_stage8b_integrated_offline test_stage8b_integration_partial
# 若已備妥額外 Integration Kit 測試及 fixtures
python -m unittest -v test_causal_stage8 test_causal_stage8b test_causal_stage8b_pilot_mock
python pymarl2_BC/src/run_stage8b_integrated.py smoke --seed 67 --agent-id 0 --output-dir "$out/smoke"
python "$p/test_loss.py" -v
python "$p/audit.py" "$out/dev" --history
python "$p/analyze.py" "$out/dev" "$out/results"
python "$p/verify.py" "$out/results"
```

同一 dev 目錄重下 audit 指令會略過已保存且版本一致的事件。此實作限定歷史開發，遇非預期運算錯誤會留下失敗檔並停止。未完成正式失敗回退全流程、跨重啟硬時限或多強度獨立實驗。缺乏分強度獨立樣本，未製作強度增益曲線或部署效能圖。下一步先恢復原 Filter、核對 WSL 歷史並依原協定驗收。若無法恢復，另立經審查的新來源清單，在固定輸入核對分群、門檻、接受集合、替換及梯度後再決定是否採用。舊協定維持原樣。
