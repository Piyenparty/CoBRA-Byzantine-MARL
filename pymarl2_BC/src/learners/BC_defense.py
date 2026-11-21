# ======================================================================
        # 🛡️ [防禦區] 情境感知特徵漏斗防禦 (Context-Aware Feature Funnel Defense)
        # ======================================================================
        # 可選: "none", "full", "hdbscan_double_check"
        defense_mode = "none"
        
        original_mac_out = mac_out_to_defend.clone()
        n_agents = mac_out_to_defend.shape[2]

        if defense_mode == "none":
            # 【防禦關閉】：讓攻擊者生成的毒藥直接進入系統
            final_defended_qvals = mac_out_to_defend
            
            with open("high_variance_defense_log.txt", "a", encoding="utf-8") as f_log:
                f_log.write(f"⚠️ [防禦關閉] 毒藥已直接注入系統！(請觀察模型是否崩潰)\n")
                f_log.write("-" * 60 + "\n")
                
        elif defense_mode == "full":
            # ------------------------------------------------------------------
            # 📍 Stage 1: 動態變異數裁減 (Z-Score Magnitude Clipping)
            # ------------------------------------------------------------------
            Q_med = mac_out_to_defend.median(dim=2, keepdim=True)[0]
            dist_to_med = th.norm(mac_out_to_defend - Q_med, p=2, dim=3)

            mu_dist = dist_to_med.mean(dim=2, keepdim=True)
            std_dist = dist_to_med.std(dim=2, keepdim=True)

            k_coef = 2.0 
            tau_def = mu_dist + k_coef * std_dist

            #scale = th.clamp(tau_def / (dist_to_med + 1e-8), max=1.0)
            #scale = scale.unsqueeze(3) 
            #stage1_qvals = Q_med + (mac_out_to_defend - Q_med) * scale

            # ------------------------------------------------------------------
            # 📍 Stage 1: 消融實驗 動態變異數裁減 
            # ------------------------------------------------------------------
            # 為了測試 Stage 1 的必要性，此階段不進行任何極端值裁減。
            # 直接將原始 Q 值 (mac_out_to_defend) 賦值給 stage1_qvals，傳遞給後續階段。
            stage1_qvals = mac_out_to_defend.clone()
 
            # ------------------------------------------------------------------
            # 📍 Stage 2: 方向特徵萃取 (Directional Profiling) - 【只觀察不殺人】
            # ------------------------------------------------------------------
            cos_sim = th.nn.functional.cosine_similarity(stage1_qvals, Q_med, dim=3)
            # ⚠️ 注意：這裡不進行強制覆寫，直接把 stage1_qvals 傳給 Stage 3

            # ------------------------------------------------------------------
            # 📍 Stage 3: 大小與角度的聯合精準篩查 (Joint Magnitude-Angle Sybil Filtering)
            # ------------------------------------------------------------------
            # ⚠️ 輸入直接使用 Stage 1 的結果
            q_i = stage1_qvals.unsqueeze(3) 
            q_j = stage1_qvals.unsqueeze(2) 
            l2_dist = th.norm(q_i - q_j, p=2, dim=4) 
            
            theta_col = 1e-4  
            # 🛡️ 關鍵：只要有 1 個人跟你一模一樣 (2人成虎)，就判定為共謀！
            identical_peers = (l2_dist < theta_col).sum(dim=3) - 1 
            is_sybil = (identical_peers >= 1).float().unsqueeze(3)
            
            final_defended_qvals = stage1_qvals * (1 - is_sybil) + Q_med * is_sybil

        elif defense_mode == "hdbscan_double_check":
            # ------------------------------------------------------------------
            # 📍 全新防禦架構：基於 HDBSCAN 與大小特徵的雙重確診 (Double Confirmation)
            # ------------------------------------------------------------------
            

            # 【預處理】將 6 維特徵展平為 2 維，方便計算全局距離 [n_agents, features]
            flat_qvals = mac_out_to_defend.transpose(0, 2).reshape(n_agents, -1)
            
            # --- 第一步：基於 Q 值的方向萃取與 HDBSCAN 分群 ---
            q_i = flat_qvals.unsqueeze(1) 
            q_j = flat_qvals.unsqueeze(0) 
            # 計算成對餘弦距離矩陣 D
            cos_sim_matrix = th.nn.functional.cosine_similarity(q_i, q_j, dim=2)
            D_matrix = 1.0 - cos_sim_matrix 
            
            # 轉換為 numpy 並執行 HDBSCAN
            D_np = D_matrix.detach().cpu().numpy()
            clusterer = HDBSCAN(min_cluster_size=2, metric='precomputed')
            labels = clusterer.fit_predict(D_np)
            
            # --- 第二步：建立全局安全基準（Safe Baseline M_safe） ---
            noise_indices = [i for i, lbl in enumerate(labels) if lbl == -1]
            
            if len(noise_indices) > 0:
                # 正常情況：使用被判定為 Noise 的正常探索者之中位數
                M_safe = flat_qvals[noise_indices].median(dim=0)[0]
            else:
                # 極端邊界防護：如果所有人都被分群了(無 Noise)，退回使用全域中位數
                M_safe = flat_qvals.median(dim=0)[0]

            # --- 第三步：計算各節點的特徵差異與雙重指標確診 ---
            # 計算所有 agent 距離 M_safe 的 L2 偏差大小 (d_i)
            d_dist = th.norm(flat_qvals - M_safe.unsqueeze(0), p=2, dim=1) # shape: [n_agents]
            
            # 初始化共謀遮罩 V_i (預設 1 為安全，0 為共謀)
            V_mask = th.ones(n_agents, device=mac_out_to_defend.device)
            
            # ⚠️ 這裡的閾值需要根據你的環境 (如 HalfCheetah) 觀察 d_dist 的正常範圍來微調
            tau_comp = 1e-2  # 條件一閾值：群內數值複製的容忍度 (越小越嚴格)
            tau_dev = 2.0    # 條件二閾值：視為具備實質破壞力的偏差下限 (超過才算有威脅)
            
            unique_clusters = set(labels) - {-1} # 取得所有嫌疑群體標籤 (排除 Noise)
            
            for k in unique_clusters:
                cluster_idx = [i for i, lbl in enumerate(labels) if lbl == k]
                cluster_d = d_dist[cluster_idx]
                
                # 條件一：群內緊密性 (與中位數差異幾乎一樣)
                delta_compact = cluster_d.max() - cluster_d.min()
                
                # 條件二：群體對基準的偏差夠大 (發動邊界極限攻擊)
                mu_dev = cluster_d.mean()
                
                # 🛡️ 雙重確診判決
                if delta_compact < tau_comp and mu_dev > tau_dev:
                    # 確診為共謀攻擊者，標記為 0
                    for idx in cluster_idx:
                        V_mask[idx] = 0.0
                        
            # --- 第四步：依據確診結果執行剔除與 (準備) Stake 發放 ---
            # 展開 V_mask 以對齊原始張量形狀 [1, 1, n_agents, 1]
            mask_shape = [1] * mac_out_to_defend.dim()
            mask_shape[2] = n_agents
            V_expanded = V_mask.view(*mask_shape)
            
            Q_med_global = mac_out_to_defend.median(dim=2, keepdim=True)[0]
            dist_to_med = th.norm(mac_out_to_defend - Q_med_global, p=2, dim=3)
            
            # 將確診共謀者的數值替換為全域中位數 (或直接剔除，取決於你的聚合函數)
            final_defended_qvals = mac_out_to_defend * V_expanded + Q_med_global * (1 - V_expanded)
            
            # 💡 [Stake 發放提醒] 
            # 變數 V_mask 儲存了這回合的確診結果 (1.0 = 正常, 0.0 = 共謀壞人)。
            # 你可以將 V_mask 回傳或記錄下來，在後續 Stake 更新演算法中：
            # if V_mask[i] == 1.0 -> 增加 Stake
            # if V_mask[i] == 0.0 -> 大幅扣除 Stake

            # ==================================================================
            # 📝 防禦日誌
            # ==================================================================
            if defense_mode == "full":
                orig_dist = dist_to_med[0, 0, :].detach().cpu().numpy()
                tau_val = tau_def[0, 0, 0].detach().cpu().numpy()
                is_sybil_val = is_sybil[0, 0, :, 0].detach().cpu().numpy()
                cos_sim_val = cos_sim[0, 0, :].detach().cpu().numpy()
            
                caught_by_zscore = []
                caught_by_sybil = []
            
                for i in range(n_agents):
                    if orig_dist[i] > tau_val:
                        caught_by_zscore.append(i) 
                    if is_sybil_val[i] > 0:
                        caught_by_sybil.append(i)  
                    
                import numpy as np
                with open("high_variance_defense_log.txt", "a", encoding="utf-8") as f_log:
                    f_log.write(f"📊 [動態邊界]: 均距 {mu_dist[0,0,0]:.4f} | 標差 {std_dist[0,0,0]:.4f} | 裁減線 {tau_val:.4f}\n")
                    f_log.write(f"📐 [角度觀察]: {np.round(cos_sim_val, 2)}\n")
                    f_log.write(f"🛑 [Z-Score 變異數攔截]: {caught_by_zscore}\n")
                    f_log.write(f"🕵️‍♂️ [Sybil 共謀攔截]: {caught_by_sybil}\n")
                    f_log.write("-" * 60 + "\n")

        # ======================================================================
        # 將最終數據寫回 (不管有無防禦，統一寫回)
        # ======================================================================