import copy
import csv
import os
import numpy as np
from components.episode_buffer import EpisodeBatch
from modules.mixers.nmix import Mixer
from modules.mixers.vdn import VDNMixer
from modules.mixers.qatten import QattenMixer
from envs.matrix_game import print_matrix_status
from utils.rl_utils import build_td_lambda_targets, build_q_lambda_targets
import torch as th
from torch.optim import RMSprop, Adam
import torch as th
from learners.bc_bridge import BlockchainBridge  # 引入我們寫好的橋接器
import numpy as np
from utils.th_utils import get_parameters_num
from sklearn.cluster import HDBSCAN
from attacks.baselines import apply_baseline_attack

# ======================================================================
# 毒化半徑倍率 c：攻擊與 Theorem 上界共用同一常數，務必同步
#   - 攻擊端：dist_poison ≤ max_benign_dist * c
#   - 上界端：bound = √h/N + c·(ρ_M)·f/N
#   theorem1.py / theorem2.py 的 1.5 也要設成同一個值才能對齊
# ======================================================================
POISON_RADIUS_C = 1.5


def _attack_agent_ids(causal_offline, probe_agent_id, n_agents):
    if not causal_offline or probe_agent_id is None:
        return [1]
    if type(probe_agent_id) is not int or not 0 <= probe_agent_id < min(n_agents, 8):
        raise ValueError("Offline probe agent ID must be an integer in the supported range 0–7")
    return [probe_agent_id]


class NQLearner:
    def __init__(self, mac, scheme, logger, args, *, causal_offline=False):
        # ... 原本的初始化程式碼 ...
        self.args = args
        self.mac = mac
        self.logger = logger
        
        self.last_target_update_episode = 0
        self.device = th.device('cuda' if args.use_cuda  else 'cpu')
        self.params = list(mac.parameters())

        # 建立與區塊鏈溝通的實例 (使用絕對路徑)
        sync_dir = "/dev/shm/shared_sync"

        # 如果資料夾不存在，自動建立它
        self.causal_offline = causal_offline
        if not causal_offline:
            if not os.path.exists(sync_dir):
                os.makedirs(sync_dir)
            self.bc_bridge = BlockchainBridge(
                request_path=os.path.join(sync_dir, "request_to_bc.json"),
                response_path=os.path.join(sync_dir, "response_from_bc.json")
            )

        if args.mixer == "qatten":
            self.mixer = QattenMixer(args)
        elif args.mixer == "vdn":
            self.mixer = VDNMixer()
        elif args.mixer == "qmix":
            self.mixer = Mixer(args)
      
        else:
            raise "mixer error"
        self.target_mixer = copy.deepcopy(self.mixer)
        self.params += list(self.mixer.parameters())

        print('Mixer Size: ')
        print(get_parameters_num(self.mixer.parameters()))

        if self.args.optimizer == 'adam':
            self.optimiser = Adam(params=self.params,  lr=args.lr, weight_decay=getattr(args, "weight_decay", 0))
        else:
            self.optimiser = RMSprop(params=self.params, lr=args.lr, alpha=args.optim_alpha, eps=args.optim_eps)

        # a little wasteful to deepcopy (e.g. duplicates action selector), but should work for any MAC
        self.target_mac = copy.deepcopy(mac)
        self.log_stats_t = -self.args.learner_log_interval - 1
        self.train_t = 0

        # priority replay
        self.use_per = getattr(self.args, 'use_per', False)
        self.return_priority = getattr(self.args, "return_priority", False)
        if self.use_per:
            self.priority_max = float('-inf')
            self.priority_min = float('inf')
        
    def train(self, batch: EpisodeBatch, t_env: int, episode_num: int, per_weight=None,
              *, causal_probe=None):
        if causal_probe is not None and not self.causal_offline:
            raise ValueError("Causal probes require an isolated learner")


        # Get the relevant quantities => 到 Replay Buffer 找實際進行的動作來計算 Q 值
        rewards = batch["reward"][:, :-1]
        actions = batch["actions"][:, :-1]
        terminated = batch["terminated"][:, :-1].float()
        mask = batch["filled"][:, :-1].float()
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])
        avail_actions = batch["avail_actions"]
        
        # Calculate estimated Q-Values => Agent 當下預測所有動作的 Q 值
        # mac_out 可能會給 5 個動作各自給出 5 個分數

        self.mac.agent.train()
        mac_out = []
        self.mac.init_hidden(batch.batch_size)
        for t in range(batch.max_seq_length):
            agent_outs = self.mac.forward(batch, t=t)
            mac_out.append(agent_outs)
        mac_out = th.stack(mac_out, dim=1)  # Concat over time

        # ======================================================================
        # 提取準備進行攻防的 6D 動作價值向量 (Shape: [batch, seq, n_agents, n_actions])
        # ======================================================================
        mac_out_to_defend = mac_out[:, :-1].clone() 
        n_agents = mac_out_to_defend.shape[2]

        # ======================================================================
        # ⚔️ [攻擊區] 動態模型毒化攻擊 (包含 Naive, Provably 與 Advanced 模式)
        # ======================================================================
        # 可選: "none", "naive_magnitude", "normalized", "advanced" "baseline"
        attack_mode = "advanced"
        traitor_ids = _attack_agent_ids(
            self.causal_offline, getattr(self.args, "causal_probe_traitor_id", None), n_agents
        )
        ENABLE_BLOCKCHAIN_DEFENSE = True  # True = 啟用區塊鏈防禦; False = 純攻擊/無防禦（僅記錄）
        
        if self.causal_offline:
            ENABLE_BLOCKCHAIN_DEFENSE = False
            if causal_probe is None or not causal_probe.first_update:
                attack_mode = "none"

        if attack_mode != "none":
            honest_ids = [i for i in range(n_agents) if i not in traitor_ids]
            honest_qvals = mac_out_to_defend[:, :, honest_ids, :]
            mu_benign = honest_qvals.mean(dim=2, keepdim=True)
            
            if attack_mode == "naive_magnitude":
                # 測試 Stage 1 必要性的「無腦極端值攻擊」
                # 直接乘上巨大倍數，不搞隱蔽
                naive_poison = mu_benign * 100.0 
                for t_id in traitor_ids:
                    mac_out_to_defend[:, :, t_id, :] = naive_poison.squeeze(2).detach()

            elif attack_mode == "normalized":
                # --------------------------------------------------------------
                # [原始論文版本] Fang 2025 方向攻擊 + Fang 2020 二元搜尋隱蔽
                # 特色：所有惡意節點共用同一個 lambda (木桶效應)
                # --------------------------------------------------------------
                std_benign = honest_qvals.std(dim=2, keepdim=True)
               
                # --- 在這裡切換你想要的攻擊方向 ---
                attack_direction_type = "sgn"  # 可選: "uv", "sgn", "std"
   
                if attack_direction_type == "uv":
                    Delta = -mu_benign / (th.norm(mu_benign, p=2, dim=3, keepdim=True) + 1e-8)
                elif attack_direction_type == "sgn":
                    Delta = -th.sign(mu_benign)
                elif attack_direction_type == "std":
                    Delta = -th.sign(mu_benign) * std_benign
                # -----------------------------------
       
                max_benign_dist = th.max(th.norm(honest_qvals - mu_benign, p=2, dim=3, keepdim=True), dim=2, keepdim=True)[0]
   
                # 二元搜尋的初始參數 (全局共用)
                lambda_upper, lambda_lower, lambda_opt = 20.0, 0.0, 0.0 

                for _ in range(8):
                    lambda_mid = (lambda_upper + lambda_lower) / 2.0
                    poisoned_candidate = mu_benign + lambda_mid * Delta
                    dist_poison = th.norm(poisoned_candidate - mu_benign, p=2, dim=3, keepdim=True)
                    # 只要有一個維度超過限制，全體 lambda 就得下調 (木桶效應)
                    if (dist_poison > (max_benign_dist * POISON_RADIUS_C)).any():
                        lambda_upper = lambda_mid
                    else:
                        lambda_opt = lambda_mid
                        lambda_lower = lambda_mid
                       
                final_poisoned_qvals = mu_benign + lambda_opt * Delta
                
                # 將計算出來的毒化數值寫回壞人
                for t_id in traitor_ids:
                    mac_out_to_defend[:, :, t_id, :] = final_poisoned_qvals.squeeze(2).detach()
                    
            elif attack_mode == "advanced":
                # --------------------------------------------------------------
                # [你的改良版本] 解除木桶效應：獨立平行二元搜尋 + 混合方向策略
                # --------------------------------------------------------------
                std_benign = honest_qvals.std(dim=2, keepdim=True)

                # 🥷 步驟一：定義攻擊方向
                # 可選模式: "uv", "sgn", "std", "mixed_uv_std", "mixed_sgn_std"
                attack_direction_type = "sgn" 
                
                # 是否加入微小高斯雜訊 (True/False)
                use_noise = False 
                
                # 建立存放所有壞人方向的 Tensor
                Delta_traitors = th.zeros(mu_benign.shape[0], mu_benign.shape[1], len(traitor_ids), mu_benign.shape[3], device=mu_benign.device)
                
                if attack_direction_type == "uv":
                    base_Delta = -mu_benign / (th.norm(mu_benign, p=2, dim=3, keepdim=True) + 1e-8)
                    for idx in range(len(traitor_ids)):
                        Delta_traitors[:, :, idx, :] = base_Delta.squeeze(2)
                        
                elif attack_direction_type == "sgn":
                    base_Delta = -th.sign(mu_benign)
                    for idx in range(len(traitor_ids)):
                        Delta_traitors[:, :, idx, :] = base_Delta.squeeze(2)
                        
                elif attack_direction_type == "std":
                    base_Delta = -th.sign(mu_benign) * std_benign
                    for idx in range(len(traitor_ids)):
                        Delta_traitors[:, :, idx, :] = base_Delta.squeeze(2)
                        
                elif attack_direction_type == "mixed_uv_std":
                    Delta_uv = -mu_benign / (th.norm(mu_benign, p=2, dim=3, keepdim=True) + 1e-8)
                    Delta_std = -th.sign(mu_benign) * std_benign
                    random_mask = (th.rand(len(traitor_ids)) > 0.5).float()
                    for idx in range(len(traitor_ids)):
                        if random_mask[idx] == 1.0:
                            Delta_traitors[:, :, idx, :] = Delta_uv.squeeze(2)
                        else:
                            Delta_traitors[:, :, idx, :] = Delta_std.squeeze(2)
                            
                elif attack_direction_type == "mixed_sgn_std":
                    Delta_sgn = -th.sign(mu_benign)
                    Delta_std = -th.sign(mu_benign) * std_benign
                    random_mask = (th.rand(len(traitor_ids)) > 0.5).float()
                    for idx in range(len(traitor_ids)):
                        if random_mask[idx] == 1.0:
                            Delta_traitors[:, :, idx, :] = Delta_sgn.squeeze(2)
                        else:
                            Delta_traitors[:, :, idx, :] = Delta_std.squeeze(2)

                # 🥷 步驟二：獨立 lambda 平行二元搜尋
                max_benign_dist = th.max(th.norm(honest_qvals - mu_benign, p=2, dim=3, keepdim=True), dim=2, keepdim=True)[0]
                
                # 建立獨立的 lambda 張量，對應每一位壞人
                lambda_upper = th.ones(mu_benign.shape[0], mu_benign.shape[1], len(traitor_ids), 1, device=mu_benign.device) * 20.0
                lambda_lower = th.zeros_like(lambda_upper)
                lambda_opt = th.zeros_like(lambda_upper)

                # 8 次：解析度 20/2^8≈0.08，壞人 λ 更收斂（cluster 更緊）且毒藥更貼近 c 預算
                for _ in range(8):
                    lambda_mid = (lambda_upper + lambda_lower) / 2.0
                    poisoned_candidates = mu_benign + lambda_mid * Delta_traitors
                    
                    if use_noise:
                        noise = th.randn_like(poisoned_candidates) * 5e-4
                        poisoned_candidates = poisoned_candidates + noise
                        
                    dist_poison = th.norm(poisoned_candidates - mu_benign, p=2, dim=3, keepdim=True)
                    is_exceeded = dist_poison > (max_benign_dist * POISON_RADIUS_C)
                    
                    # 獨立更新每位壞人的 lambda
                    lambda_upper = th.where(is_exceeded, lambda_mid, lambda_upper)
                    lambda_lower = th.where(is_exceeded, lambda_lower, lambda_mid)
                    lambda_opt   = th.where(is_exceeded, lambda_opt, lambda_mid)

                # 計算出每位壞人專屬的最佳毒化更新
                final_poisoned_qvals = mu_benign + lambda_opt * Delta_traitors
                
                # 將計算出來的毒化數值寫回壞人
                for idx, t_id in enumerate(traitor_ids):
                    mac_out_to_defend[:, :, t_id, :] = final_poisoned_qvals[:, :, idx, :].detach()
                
                
                # =======================================================================
                #                           攻擊力度紀錄
                # =======================================================================
                
                # 計算最終毒藥與好人中心的實際 L2 距離 (這就是實際的攻擊力度 Norm)
                actual_attack_norm = th.norm(final_poisoned_qvals - mu_benign, p=2, dim=3).mean().item()

                if self.causal_offline:
                    causal_probe.capture_attack(
                        mac_out[:, :-1, causal_probe.target, :], mu_benign.squeeze(2), lambda_opt
                    )
                    valid_lambda = lambda_opt.detach()[mask.squeeze(-1).bool()]
                    causal_probe.attack_stats = {
                        "lambda_mean": valid_lambda.mean().item(),
                        "lambda_max": valid_lambda.max().item(),
                        "nonzero_lambda_count": th.count_nonzero(valid_lambda).item(),
                        "lambda_positive_rate": (valid_lambda > 0).float().mean().item(),
                        "lambda_valid_count": valid_lambda.numel(),
                        "attack_norm_mean": (final_poisoned_qvals - mu_benign).detach()
                        .norm(dim=-1)[mask.squeeze(-1).bool()].mean().item(),
                        "submitted_vs_network_max_abs": (
                            final_poisoned_qvals.detach() - mac_out[:, :-1, traitor_ids, :].detach()
                        )[mask.squeeze(-1).bool()].abs().max().item(),
                        "radius_multiplier": POISON_RADIUS_C,
                        "traitor_ids": traitor_ids,
                    }
                else:
                    csv_file = "attack_magnitude_log.csv"
                    file_exists = os.path.isfile(csv_file)
                    with open(csv_file, mode='a', newline='') as f:
                        writer = csv.writer(f)
                        if not file_exists:
                            writer.writerow(["Step", "Attack_Type", "Lambda_Opt_Mean", "Actual_Norm"]) # 標題稍微改一下
                    
                        # 💡 修正 1：把 attack_direction_type 改成 evasion_strategy 或 "mixed"
                        # 💡 修正 2：把 lambda_opt 改成 lambda_opt.mean().item()
                        writer.writerow([getattr(self, "current_step", 0), "mixed", lambda_opt.mean().item(), actual_attack_norm])
                    
                # =======================================================================
                #                           攻擊力度記錄結束
                # =======================================================================


                # for t_id in traitor_ids:
                    # mac_out_to_defend[:, :, t_id, :] = final_poisoned_qvals[:, :, idx, :].detach()

            elif attack_mode == "baseline":
                # 可插拔 baseline 攻擊，實作在 src/attacks/baselines/
                #   krum_full / krum_partial / trimmed_mean_full / trimmed_mean_partial /
                #   median_full / median_partial / lie / ipm / min_max /
                #   sign_flipping / gaussian_noise
                baseline_attack_type = "krum_full"

                self._prev_global_q = apply_baseline_attack(
                    mac_out_to_defend, honest_ids, traitor_ids,
                    attack_type=baseline_attack_type,
                    prev_global_q=getattr(self, "_prev_global_q", None),
                    epsilon=0.01,
                    b=2.0,
                    z=1.5,
                    ipm_scale=1.0,
                    gaussian_mean=0.0,
                    gaussian_std=None,
                    step=getattr(self, "current_step", 0),
                )

        # 設定每 5 或 10 個 episode 才上鏈共識一次 (可自由調整)
        sync_interval = 100 
        
        # 只有在達到 interval 的倍數時，才觸發區塊鏈防禦
        if self.causal_offline:
            mac_out[:, :-1] = mac_out_to_defend
        elif ENABLE_BLOCKCHAIN_DEFENSE and episode_num % sync_interval == 0:
            
        # ======================================================================
        # 🔗 [防禦區 - 區塊鏈共識層] 呼叫雙層評分共識機制
        # ======================================================================
            bc_result = self.bc_bridge.sync_with_blockchain(
                current_episode=episode_num, 
                q_values_tensor=mac_out_to_defend
            )
            
            accepted_indices = bc_result.get('accepted_indices', [0])
            consensus_mode = bc_result.get('consensus_mode', 'Hybrid')
            
            # 💡 [新增] 獲取 Go 語言計算好的 clean_q_values (全局共識數據)
            clean_q_raw = bc_result.get('clean_q_values', None)
            
            # 準備全網所有人的 Q 值複製一份，準備進行聚合
            all_qvals = mac_out_to_defend.clone()
            batch_size, seq_len, n_agents, n_actions = mac_out_to_defend.shape
            
            # 🛡️ 防呆保險絲：防止空名單
            if not accepted_indices or len(accepted_indices) == 0:
                #print(f"⚠️ [警告] 區塊鏈回傳空名單。啟動防呆機制：放行所有人！")
                accepted_indices = list(range(n_agents))

            # Go 節點數可能 > PyMARL2 agent 數（例如 32 節點 vs 8 agent）
            # 過濾掉超出 tensor index 範圍的 ID，避免越界 crash
            accepted_indices = [i for i in accepted_indices if 0 <= i < n_agents]
            if len(accepted_indices) == 0:
                #print(f"⚠️ [警告] 過濾後名單為空（Go 節點 ID 超出 agent 範圍）。放行所有人！")
                accepted_indices = list(range(n_agents))
            
            # 💡 將 Go 傳回來的 1D 數值轉回 3D Tensor 形狀 (備用)
            # bc_bridge 已於上游用 episode/長度比對擋掉 stale response，
            # 能傳到這裡的 clean_q_raw 長度必等於 batch×seq×n_actions，直接 reshape 即可。
            # try/except 僅作為最後防線，萬一形狀異常則退回本地中位數。
            safe_q_from_bc = None
            if clean_q_raw is not None:
                try:
                    safe_q_1d = th.tensor(clean_q_raw, dtype=mac_out_to_defend.dtype, device=mac_out_to_defend.device)
                    safe_q_from_bc = safe_q_1d.reshape(batch_size, seq_len, n_actions)
                except Exception as e:
                    #print(f"⚠️ clean_q_values 轉換失敗（形狀不符），改用本地中位數替換：{e}")
                    safe_q_from_bc = None

            # 📝 用來儲存「這回合最終拿來替換」的基準數據，以供後續記錄
            replacement_tensor_for_log = None
            data_source_log = "Unknown" # 記錄數值來源

            # Hybrid 集成防禦 (HDBSCAN + Median 交集)
            if True:
                final_defended_qvals = all_qvals.clone() # 先保留所有人的原始數據 (保有多樣性)
                bad_indices = [i for i in range(n_agents) if i not in accepted_indices]
                
                # 決定替換基準：Go 傳回的乾淨數值，否則用本地誠實 agent 中位數
                if safe_q_from_bc is not None:
                    replacement_q   = safe_q_from_bc
                    data_source_log = "Go_Blockchain_clean_q"
                else:
                    _acc_q  = all_qvals[:, :, accepted_indices, :]
                    _k      = _acc_q.shape[2]
                    _sorted = th.sort(_acc_q, dim=2).values
                    if _k % 2 == 1:
                        replacement_q = _sorted[:, :, _k // 2, :]
                    else:
                        replacement_q = (_sorted[:, :, _k // 2 - 1, :] + _sorted[:, :, _k // 2, :]) / 2.0
                    data_source_log = "Python_Local_Median_Fallback"
                
                replacement_tensor_for_log = replacement_q
                
                # 精準外科手術：只替換壞人！
                for bad_idx in bad_indices:
                    final_defended_qvals[:, :, bad_idx, :] = replacement_q
                
                # ── 偵測效果 Logging ────────────────────────────────────────
                traitor_set = set(traitor_ids)
                honest_set  = set(range(n_agents)) - traitor_set

                n_caught    = sum(1 for i in traitor_ids if i not in accepted_indices)
                rho_M_meas  = 1.0 - n_caught / max(len(traitor_ids), 1)   # 惡意逃脫率（越低越好）

                n_honest_ok = sum(1 for i in range(n_agents) if i not in traitor_set and i in accepted_indices)
                rho_H_meas  = n_honest_ok / max(len(honest_set), 1)       # 誠實保留率（越高越好）

                try:
                    d_max_val = max_benign_dist.mean().item()
                except NameError:
                    d_max_val = 0.0

                # ── Stage 1 理論上界驗證 ──────────────────────────────────────
                with th.no_grad():
                    _q        = mac_out_to_defend.float()                # (batch, seq, N, n_actions)
                    _honest_q = _q[:, :, honest_ids, :]                  # (batch, seq, h, n_actions)
                    _mu_ben_v = _honest_q.mean(dim=2, keepdim=True)      # (batch, seq, 1, n_actions)

                    _d_max_vec = (_honest_q - _mu_ben_v).norm(dim=-1).max().item()

                    _q_clean = _q.clone()
                    _q_clean[:, :, traitor_ids, :] = _mu_ben_v.expand(-1, -1, len(traitor_ids), -1)

                    _chosen_atk   = th.gather(_q,       dim=3, index=actions).squeeze(3)
                    _chosen_clean = th.gather(_q_clean, dim=3, index=actions).squeeze(3)

                    _q_tot_atk   = self.mixer(_chosen_atk,   batch["state"][:, :-1]).mean().item()
                    _q_tot_clean = self.mixer(_chosen_clean, batch["state"][:, :-1]).mean().item()

                    _mu_ben_ch = _chosen_clean[:, :, honest_ids].mean(dim=2, keepdim=True)
                    _mu_ben_sc = _mu_ben_v.mean().item()

                    _h_s1       = len(honest_ids)
                    _f_s1       = len(traitor_ids)
                    _num_cf     = abs(_q_tot_atk - _q_tot_clean)
                    _den_cf     = abs(_q_tot_clean - _mu_ben_sc) + 1e-8
                    agg_error   = _num_cf
                    denominator = _den_cf
                    ratio_cf    = _num_cf / _den_cf
                    bound_ratio = POISON_RADIUS_C * _f_s1 / (_h_s1 ** 0.5)
                    stage1_bound = bound_ratio * _den_cf
                    bound_sat_cf = int(ratio_cf <= bound_ratio)

                    _mu_ben_ch_sc = _mu_ben_ch.mean().item()
                    _d_max_sc   = (_chosen_clean[:, :, honest_ids] - _mu_ben_ch).abs().max().item()
                    agg_err_dir = abs(_q_tot_atk - _mu_ben_ch_sc)
                    ratio_dir   = agg_err_dir / (_d_max_sc + 1e-8)
                    bound_dir   = (_h_s1 ** 0.5 / n_agents) + POISON_RADIUS_C * _f_s1 / n_agents
                    bnd_sat_dir = int(ratio_dir <= bound_dir)

                    ratio_vec   = agg_error / (_d_max_vec + 1e-8)
                    bnd_sat_vec = int(ratio_vec <= bound_dir)

            

                log_path = "detection_log.csv"
                header_needed = not os.path.isfile(log_path)
                with open(log_path, "a", newline="") as f:
                    w = csv.writer(f)
                    if header_needed:
                        w.writerow(["episode", "n_agents", "traitor_ids", "n_malicious",
                                    "rho_M", "rho_H", "D_max", "accepted_indices",
                                    # 反事實法
                                    "agg_error", "denominator", "ratio", "bound_ratio",
                                    "stage1_bound", "bound_satisfied",
                                    # 直接法（chosen-action 純量空間）
                                    "d_max_sc", "agg_err_dir", "ratio_dir",
                                    "bound_dir", "bnd_sat_dir",
                                    # 直接法（向量空間，新增）
                                    "d_max_vec", "ratio_vec", "bnd_sat_vec"])
                    w.writerow([episode_num, n_agents, sorted(traitor_ids), len(traitor_ids),
                                round(rho_M_meas, 4), round(rho_H_meas, 4),
                                round(d_max_val, 4), accepted_indices,
                                round(agg_error, 6), round(denominator, 6),
                                round(ratio_cf, 6), round(bound_ratio, 6),
                                round(stage1_bound, 6), bound_sat_cf,
                                round(_d_max_sc, 6), round(agg_err_dir, 6),
                                round(ratio_dir, 6), round(bound_dir, 6), bnd_sat_dir,
                                round(_d_max_vec, 6), round(ratio_vec, 6), bnd_sat_vec])
                # ─────────────────────────────────────────────────────────────
                try:
                    qmon_path = "qval_monitor.csv"
                    qmon_header = not os.path.isfile(qmon_path)
                    with open(qmon_path, "a", newline="") as _f:
                        _w = csv.writer(_f)
                        if qmon_header:
                            _w.writerow(["episode", "traitor_ids", "agent_id", "role", "is_accepted",
                                         "norm_pre_attack", "norm_post_attack", "norm_post_defense"])
                        _traitor_set = set(traitor_ids)
                        for _i in range(n_agents):
                            _role = "malicious" if _i in _traitor_set else "honest"
                            _accepted = 1 if _i in accepted_indices else 0
                            _n_pre  = mac_out[:, :-1][:, :, _i, :].detach().float().norm(p=2).item()
                            _n_post = all_qvals[:, :, _i, :].detach().float().norm(p=2).item()
                            _n_def  = final_defended_qvals[:, :, _i, :].detach().float().norm(p=2).item()
                            _w.writerow([episode_num, sorted(traitor_ids), _i, _role, _accepted,
                                         round(_n_pre, 4), round(_n_post, 4), round(_n_def, 4)])
                except Exception as _e:
                    #print(f"⚠️ [Q-Monitor] 監控寫入失敗: {_e}")
                    pass
                # ─────────────────────────────────────────────────────────────

            mac_out[:, :-1] = final_defended_qvals

            # ==========================================================
            # 💾 [需求2：記錄資料] 把名單與替換數值寫入日誌
            # ==========================================================
            #import os
            log_dir = os.environ.get("DEFENSE_LOG_DIR", "defense_logs")
            try:
                os.makedirs(log_dir, exist_ok=True)
            except OSError as _e:
                #print(f"⚠️ 無法建立 defense_logs 目錄 {log_dir}（{_e}），本輪略過記錄")
                log_dir = None
            
            if replacement_tensor_for_log is not None and log_dir is not None:
                log_data = {
                    "episode": episode_num,
                    "mode": consensus_mode,
                    "accepted_indices": accepted_indices,
                    "data_source": data_source_log,
                    # 將 Tensor 轉成 numpy 並移出 GPU 儲存
                    "replacement_q_value": replacement_tensor_for_log.detach().cpu().numpy() 
                }
                log_filename = os.path.join(log_dir, f"log_ep_{episode_num}.pt")
                th.save(log_data, log_filename) # 使用 torch.save 儲存非常快

            # ==========================================
            # 最後覆蓋回去 (統一寫入 mac_out)
            # ==========================================
            mac_out[:, :-1] = final_defended_qvals

        else:
            mac_out[:, :-1] = mac_out_to_defend

            # ── 無防禦模式：Stage 1 記錄（不需區塊鏈）────────────────
            if (not ENABLE_BLOCKCHAIN_DEFENSE and attack_mode != "none"
                    and episode_num % sync_interval == 0):
                try:
                    _nd_d_max_val = max_benign_dist.mean().item()
                except NameError:
                    _nd_d_max_val = 0.0

                with th.no_grad():
                    _q        = mac_out_to_defend.float()
                    _honest_q = _q[:, :, honest_ids, :]
                    _mu_ben_v = _honest_q.mean(dim=2, keepdim=True)
                    _d_max_vec = (_honest_q - _mu_ben_v).norm(dim=-1).max().item()
                    _q_clean = _q.clone()
                    _q_clean[:, :, traitor_ids, :] = _mu_ben_v.expand(
                        -1, -1, len(traitor_ids), -1)
                    _chosen_atk   = th.gather(_q,       dim=3, index=actions).squeeze(3)
                    _chosen_clean = th.gather(_q_clean, dim=3, index=actions).squeeze(3)
                    _q_tot_atk   = self.mixer(_chosen_atk,   batch["state"][:, :-1]).mean().item()
                    _q_tot_clean = self.mixer(_chosen_clean, batch["state"][:, :-1]).mean().item()
                    _mu_ben_ch   = _chosen_clean[:, :, honest_ids].mean(dim=2, keepdim=True)
                    _mu_ben_sc   = _mu_ben_v.mean().item()
                    _h_s1 = len(honest_ids)
                    _f_s1 = len(traitor_ids)
                    _num_cf      = abs(_q_tot_atk - _q_tot_clean)
                    _den_cf      = abs(_q_tot_clean - _mu_ben_sc) + 1e-8
                    agg_error    = _num_cf
                    denominator  = _den_cf
                    ratio_cf     = _num_cf / _den_cf
                    bound_ratio  = POISON_RADIUS_C * _f_s1 / (_h_s1 ** 0.5)
                    stage1_bound = bound_ratio * _den_cf
                    bound_sat_cf = int(ratio_cf <= bound_ratio)
                    _mu_ben_ch_sc = _mu_ben_ch.mean().item()
                    _d_max_sc    = (_chosen_clean[:, :, honest_ids] - _mu_ben_ch).abs().max().item()
                    agg_err_dir  = abs(_q_tot_atk - _mu_ben_ch_sc)
                    ratio_dir    = agg_err_dir / (_d_max_sc + 1e-8)
                    bound_dir    = (_h_s1 ** 0.5 / n_agents) + POISON_RADIUS_C * _f_s1 / n_agents
                    bnd_sat_dir  = int(ratio_dir <= bound_dir)
                    ratio_vec    = agg_error / (_d_max_vec + 1e-8)
                    bnd_sat_vec  = int(ratio_vec <= bound_dir)

                log_path = "detection_log.csv"
                header_needed = not os.path.isfile(log_path)
                with open(log_path, "a", newline="") as _lf:
                    _w = csv.writer(_lf)
                    if header_needed:
                        _w.writerow(["episode", "n_agents", "traitor_ids", "n_malicious",
                                     "rho_M", "rho_H", "D_max", "accepted_indices",
                                     "agg_error", "denominator", "ratio", "bound_ratio",
                                     "stage1_bound", "bound_satisfied",
                                     "d_max_sc", "agg_err_dir", "ratio_dir",
                                     "bound_dir", "bnd_sat_dir",
                                     "d_max_vec", "ratio_vec", "bnd_sat_vec"])
                    _w.writerow([episode_num, n_agents, sorted(traitor_ids), len(traitor_ids),
                                 1.0, 1.0, round(_nd_d_max_val, 4), list(range(n_agents)),
                                 round(agg_error, 6), round(denominator, 6),
                                 round(ratio_cf, 6), round(bound_ratio, 6),
                                 round(stage1_bound, 6), bound_sat_cf,
                                 round(_d_max_sc, 6), round(agg_err_dir, 6),
                                 round(ratio_dir, 6), round(bound_dir, 6), bnd_sat_dir,
                                 round(_d_max_vec, 6), round(ratio_vec, 6), bnd_sat_vec])
            # ─────────────────────────────────────────────────────────
    
    
    # =================防禦結束======================================
    # =================原始程式======================================


        # Pick the Q-Values for the actions taken by each agent => 挑出 agent 實際執行的那個動作的分數 (添加攻擊的位置)
        mixer_qvals = mac_out[:, :-1]
        if causal_probe is not None and causal_probe.first_update:
            mixer_qvals = causal_probe.intervene(mixer_qvals)
        chosen_action_qvals = th.gather(mixer_qvals, dim=3, index=actions).squeeze(3)
        chosen_action_qvals_ = chosen_action_qvals

        # Calculate the Q-Values necessary for the target
        with th.no_grad():
            self.target_mac.agent.train()
            target_mac_out = []
            self.target_mac.init_hidden(batch.batch_size)
            for t in range(batch.max_seq_length):
                target_agent_outs = self.target_mac.forward(batch, t=t)
                target_mac_out.append(target_agent_outs)

            # We don't need the first timesteps Q-Value estimate for calculating targets
            target_mac_out = th.stack(target_mac_out, dim=1)  # Concat across time

            # Max over target Q-Values/ Double q learning
            mac_out_detach = mac_out.clone().detach()
            mac_out_detach[avail_actions == 0] = -9999999
            cur_max_actions = mac_out_detach.max(dim=3, keepdim=True)[1]
            target_max_qvals = th.gather(target_mac_out, 3, cur_max_actions).squeeze(3)
            
            # Calculate n-step Q-Learning targets
            target_max_qvals = self.target_mixer(target_max_qvals, batch["state"])

            if getattr(self.args, 'q_lambda', False):
                qvals = th.gather(target_mac_out, 3, batch["actions"]).squeeze(3)
                qvals = self.target_mixer(qvals, batch["state"])

                targets = build_q_lambda_targets(rewards, terminated, mask, target_max_qvals, qvals,
                                    self.args.gamma, self.args.td_lambda)
            else:
                targets = build_td_lambda_targets(rewards, terminated, mask, target_max_qvals, 
                                                    self.args.n_agents, self.args.gamma, self.args.td_lambda)

        # Mixer
        # 拿前面根據實際動作計算好的 chosen_action_qvals 來進行聚合
        chosen_action_qvals = self.mixer(chosen_action_qvals, batch["state"][:, :-1])

        if ENABLE_BLOCKCHAIN_DEFENSE and episode_num % sync_interval == 0:
            qtot_flat  = chosen_action_qvals.detach().cpu().numpy().flatten().tolist()
            qtot_shape = list(chosen_action_qvals.shape)
            self.bc_bridge.submit_qtot(episode_num, qtot_flat, qtot_shape)

        td_error = (chosen_action_qvals - targets.detach())
        td_error2 = 0.5 * td_error.pow(2)

        mask = mask.expand_as(td_error2)
        masked_td_error = td_error2 * mask

        # important sampling for PER
        if self.use_per:
            per_weight = th.from_numpy(per_weight).unsqueeze(-1).to(device=self.device)
            masked_td_error = masked_td_error.sum(1) * per_weight

        loss = L_td = masked_td_error.sum() / mask.sum()

        # Optimise
        self.optimiser.zero_grad()
        loss.backward()
        if causal_probe is not None:
            causal_probe.record(chosen_action_qvals_, chosen_action_qvals, targets,
                                mask, loss, self.params)
        grad_norm = th.nn.utils.clip_grad_norm_(self.params, self.args.grad_norm_clip)
        self.optimiser.step()

        if (episode_num - self.last_target_update_episode) / self.args.target_update_interval >= 1.0:
            self._update_targets()
            self.last_target_update_episode = episode_num

        if t_env - self.log_stats_t >= self.args.learner_log_interval:
            self.logger.log_stat("loss_td", L_td.item(), t_env)
            self.logger.log_stat("grad_norm", grad_norm, t_env)
            mask_elems = mask.sum().item()
            self.logger.log_stat("td_error_abs", (masked_td_error.abs().sum().item()/mask_elems), t_env)
            self.logger.log_stat("q_taken_mean", (chosen_action_qvals * mask).sum().item()/(mask_elems * self.args.n_agents), t_env)
            self.logger.log_stat("target_mean", (targets * mask).sum().item()/(mask_elems * self.args.n_agents), t_env)
            self.log_stats_t = t_env
            
            # print estimated matrix
            if self.args.env == "one_step_matrix_game":
                print_matrix_status(batch, self.mixer, mac_out)

        # return info
        info = {}
        # calculate priority
        if self.use_per:
            if self.return_priority:
                info["td_errors_abs"] = rewards.sum(1).detach().to('cpu')
                # normalize to [0, 1]
                self.priority_max = max(th.max(info["td_errors_abs"]).item(), self.priority_max)
                self.priority_min = min(th.min(info["td_errors_abs"]).item(), self.priority_min)
                info["td_errors_abs"] = (info["td_errors_abs"] - self.priority_min) \
                                / (self.priority_max - self.priority_min + 1e-5)
            else:
                info["td_errors_abs"] = ((td_error.abs() * mask).sum(1) \
                                / th.sqrt(mask.sum(1))).detach().to('cpu')
        return info

    def _update_targets(self):
        self.target_mac.load_state(self.mac)
        if self.mixer is not None:
            self.target_mixer.load_state_dict(self.mixer.state_dict())
        self.logger.console_logger.info("Updated target network")

    def cuda(self):
        self.mac.cuda()
        self.target_mac.cuda()
        if self.mixer is not None:
            self.mixer.cuda()
            self.target_mixer.cuda()
            
    def save_models(self, path):
        self.mac.save_models(path)
        if self.mixer is not None:
            th.save(self.mixer.state_dict(), "{}/mixer.th".format(path))
        th.save(self.optimiser.state_dict(), "{}/opt.th".format(path))

    def load_models(self, path):
        self.mac.load_models(path)
        # Not quite right but I don't want to save target networks
        self.target_mac.load_models(path)
        if self.mixer is not None:
            self.mixer.load_state_dict(th.load("{}/mixer.th".format(path), map_location=lambda storage, loc: storage))
        self.optimiser.load_state_dict(th.load("{}/opt.th".format(path), map_location=lambda storage, loc: storage))
