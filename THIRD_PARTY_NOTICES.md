# 第三方授權與來源

| 元件 | 來源與狀態 |
| --- | --- |
| PyMARL2 | 保留快照附帶的 [Apache License 2.0](pymarl2_BC/LICENSE) 與 [上游歸屬資訊](pymarl2_BC/README.md)。 |
| Biscotti | [上游 DistributedML/Biscotti](https://github.com/DistributedML/biscotti) 標示 BSD-2-Clause。目前本機快照無可對照的 Git 歷史，亦未附獨立的 Biscotti 授權檔。**Pending Approval**。確認來源 commit、在地修改及授權聲明後再分發。 |
| CoBRA Q-value Bridge | `pymarl2_BC/src/learners/bc_bridge.py` 的來源及分發授權為 **Pending Approval**。 |
| Go 相依套件 | Go manifest 用於解析相依版本。各相依套件沿用自身授權，下載快取留在本機。 |

待審查範圍包含 `biscotti/DistSys/`、`biscotti/ML/Pytorch/`、`biscotti/go.mod`、`biscotti/go.sum` 和 `pymarl2_BC/src/learners/bc_bridge.py`。兩份含非空 `Skey` 的 Go 參數另按敏感檔案處理。

目前 CoBRA 專案自己的再授權範圍待權利人決定。根目錄的專案授權須在確認權利與適用範圍後建立。
