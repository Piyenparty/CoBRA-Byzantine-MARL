# Stage 8B 驗收紀錄｜PARTIAL

2026-12-17。GitHub research/stage8-candidate-coverage 基準 af080713f3d0e828133f293833fb1d07bc75a6b2。Linux 隔離工作區沒有 Windows／WSL 或原生 Git checkout。Git 盤點指令無法讀取本機，不能確認 stash、未追蹤資料、未提交或未推送的變更。未修改核心或 main。以 GitHub 逐檔讀取、CoBRA-main.7z 與 Integration Kit 重建開發副本，僅使用獨立研究分支保存結果。

## 證據與限制

- Stage 7 protocol SHA256 為 99a0edcdb00f7617c8d814c864f0dfc03612fecbee596874b5adbe315eb32783。30 個依賴有 29 個吻合，包括 Bridge。封存 Filter 5d114203…，加入觀測診斷後為 57eeeb18…，預期為 74cdb2e7…。兩版轉 LF／CRLF、UTF-8 有無 BOM 均不符。原始 Guard 拒絕，詳見 replay.log。沒有建立正式 Freeze。
- 8 份 GitHub 歷史 JSON 的 SHA 與先前盤點一致，29 個不同 Training Seed。未納入評估 Episode、排序亂數或同 Seed 的多次觀測。本機 Sacred、歷史紀錄及開發執行尚未查核，verified_all_stage1_to_stage7 維持 false。211、223、227、229 均未啟用。
- 明列九個 Stage 5–8 模組共 50/50 通過，含 Integration Kit 18 項及模擬測試。另四項開發測試通過。廣泛 discovery 曾多列一個 _FailedTest.run 並誤報 OK，未將其計入，採逐模組結果。
- Python 3.12.16、torch 2.7.1+cpu、NumPy 1.26.4、sklearn 1.6.1。Stag Hunt、QMIX、8 Agent、6 動作、200 步上限、40 次暖身、8 Replay Episode、Batch 2、單執行緒。Advanced、1 名攻擊者、sgn、半徑 1.5、無雜訊。Smoke 67/0、107/1、79/7 均捕捉指定攻擊者，各對 S1 第一名 0、0、7 執行真實 first_update，皆通過。107 的稽核對象為 0，攻擊者為 1。
- 三筆全接受。另針對開發批次出現拒絕的 173/1 重捕，同輸入兩版七項輸出、safe reference、替換雜湊相同。兩版皆誤拒 2、3 並放行 1。封存版缺少完整診斷，候選生成只在共用補充診斷下重算。此對照無法證明缺失的原版等價，更無法證明 Go 獨立共識。

## 歷史重算

16/16 Stage 7 audit plan、160 列明細與既有版本吻合。各策略分母均為 16。以下來自 historical.csv，與新捕捉分開。

|策略|候選涵蓋|Top-1|Top-2|平均池大小|
|---|---:|---:|---:|---:|
|S0|11|10|11|6.5625|
|S1|16|14|16|8|
|S2_e1|16|14|16|7.0625|
|S2_e2|16|14|16|7.5625|
|S3|16|4|4|8|

先找回原始 Filter 和完整本機資料，再查核來源並執行原 Runner freeze、pilot。若原檔無法復原，另訂經審查的新基準，不得改寫既有 SHA。
