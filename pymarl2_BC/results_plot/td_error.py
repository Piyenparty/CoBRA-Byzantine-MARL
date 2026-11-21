"""
多 seed 實驗結果繪圖腳本
論文用：td_error_abs，1/8 到 4/8 惡意比例對比
========================================================
【使用方式】
1. 修改下方「只需修改這個區塊」中的路徑
2. 執行：python td_error.py
3. 圖片會存到 OUTPUT_DIR 指定的資料夾
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import os

# ================================================================
# 【只需修改這個區塊】
# ================================================================

# ── 指標名稱設定 ─────────────────────────────────────────────────
# 需與 Sacred info.json 中的 key 完全一致
# 時步由 metric+"_T" 自動取得（Sacred 格式）
METRIC_TD      = "td_error_abs"

# ── 平滑設定 ─────────────────────────────────────────────────────
SMOOTH_WINDOW = 25          # 移動平均視窗大小（資料點數），調大=更平滑

# ── 顏色與樣式 ───────────────────────────────────────────────────
STYLE = {
    "No Attack":       {"color": "#2196F3", "ls": "-",  "lw": 2.0},
    "Ours (Proposed)": {"color": "#4CAF50", "ls": "-",  "lw": 2.0},
    "No Defense":      {"color": "gray",    "ls": "-",  "lw": 1.5}, 
}

# ── 路徑前綴 ─────────────────────────────────────────────────────
BASE    = "../results/sacred/stag_hunt/qmix_env=8_adam_td_lambda"
ND_BASE = f"{BASE}/No Defense/8_agents"
CB_BASE = f"{BASE}/td_error"                    
NA_BASE = f"{BASE}/No Attack"          

# ── 路徑設定：1/8 惡意比例 (預留空位) ───────────────────────────
DATA_1_MALICIOUS = {
    "No Attack": [
        f"{NA_BASE}/4/info.json",
        f"{NA_BASE}/5/info.json",
        f"{NA_BASE}/6/info.json",
    ],
    "No Defense": [
        f"{ND_BASE}/12.5/51/info.json",
        f"{ND_BASE}/12.5/21/info.json",
        f"{ND_BASE}/12.5/22/info.json",
        
    ],
    "Ours (Proposed)": [
        f"{CB_BASE}/12.5/34/info.json",
        f"{CB_BASE}/12.5/7/info.json",
    ],
}

# ── 路徑設定：2/8 惡意比例 ──────────────────────────────────────
DATA_2_MALICIOUS = {
    "No Attack": [
        f"{NA_BASE}/4/info.json",
        f"{NA_BASE}/5/info.json",
        f"{NA_BASE}/6/info.json",
    ],
    "No Defense": [
        f"{ND_BASE}/25/16/info.json",
        f"{ND_BASE}/25/52/info.json",
        f"{ND_BASE}/25/67/info.json",
    ],
    "Ours (Proposed)": [
        f"{CB_BASE}/25/14/info.json",
        f"{CB_BASE}/25/11/info.json",
        f"{CB_BASE}/25/5/info.json",
        f"{CB_BASE}/25/10/info.json",
    ],
}

# ── 路徑設定：3/8 惡意比例 ──────────────────────────────────────
DATA_3_MALICIOUS = {
    "No Attack": [
        f"{NA_BASE}/4/info.json",
        f"{NA_BASE}/5/info.json",
        f"{NA_BASE}/6/info.json",
    ],
    "No Defense": [
        f"{ND_BASE}/37.5/53/info.json", 
        f"{ND_BASE}/37.5/27/info.json",
        f"{ND_BASE}/37.5/3_nor/info.json",
       
    ],
    "Ours (Proposed)": [
        f"{CB_BASE}/37.5/15/info.json",
        f"{CB_BASE}/37.5/2/info.json",    
    ],
}

# ── 路徑設定：4/8 惡意比例 ──────────────────────────────────────
DATA_4_MALICIOUS = {
    "No Attack": [
        f"{NA_BASE}/4/info.json",
        f"{NA_BASE}/5/info.json",
        f"{NA_BASE}/6/info.json",
    ],
    "No Defense": [
        f"{ND_BASE}/50/54/info.json", 
        f"{ND_BASE}/50/28/info.json",
        f"{ND_BASE}/50/4_nor/info.json", 
    ],
    "Ours (Proposed)": [
        f"{CB_BASE}/50/6/info.json",
        f"{CB_BASE}/50/42/info.json",
        f"{CB_BASE}/50/45/info.json",
    ],
}

# ── 圖片輸出設定 ─────────────────────────────────────────────────
OUTPUT_DIR = f"final_result/td_error"   
DPI        = 300                 
FIG_FORMAT = "png"               

# ================================================================
# 以下不需要修改
# ================================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

def smooth(values, window):
    """移動平均平滑"""
    if window <= 1:
        return values
    kernel = np.ones(window) / window
    # 用 'same' 模式，邊界用 edge 填充
    padded = np.pad(values, (window // 2, window - 1 - window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")

def load_metric(path, metric_col):
    """
    讀取 Sacred/PyMARL 的 info.json，回傳 (steps, values)。
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到檔案：{path}")
        
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)

    step_key = metric_col + "_T"
    if metric_col not in d:
        raise ValueError(f"找不到指標 '{metric_col}' 於 {path}，現有 key：{list(d.keys())}")
    if step_key not in d:
        raise ValueError(f"找不到時步 key '{step_key}' 於 {path}")

    steps = np.array(d[step_key], dtype=float)
    vals  = np.array(d[metric_col], dtype=float)

    # 移除 NaN
    mask = ~(np.isnan(steps) | np.isnan(vals))
    return steps[mask], vals[mask]

def load_condition(paths, metric_col, smooth_w):
    """
    讀取一個條件的所有 seed，對齊到共同的 step 軸，計算 mean/std
    """
    all_steps, all_vals = [], []
    for p in paths:
        try:
            steps, vals = load_metric(p, metric_col)
            all_steps.append(steps)
            all_vals.append(vals)
        except Exception as e:
            # 只在真的有錯誤時才印出，如果路徑包含"請填入"就不印出錯誤，當作略過
            if "請填入" not in p:
                print(f"  [警告] 略過 {p}：{e}")

    if not all_vals:
        return None, None, None

    # 找所有 seed 共同的 step 範圍（取交集）
    step_min = max(s[0]  for s in all_steps)
    step_max = min(s[-1] for s in all_steps)
    n_points = min(len(s) for s in all_steps)
    common_steps = np.linspace(step_min, step_max, n_points)

    # 內插到共同軸
    interp_vals = []
    for steps, vals in zip(all_steps, all_vals):
        v_interp = np.interp(common_steps, steps, vals)
        v_smooth = smooth(v_interp, smooth_w)
        interp_vals.append(v_smooth)

    interp_vals = np.array(interp_vals)
    mean = interp_vals.mean(axis=0)
    std  = interp_vals.std(axis=0)
    return common_steps, mean, std

def plot_metric(ax, data_dict, metric_col, smooth_w, title):
    """
    在 ax 上畫出一個指標的所有條件（mean ± std）
    """
    for label, paths in data_dict.items():
        style = STYLE.get(label, {"color": "gray", "ls": "-", "lw": 1.5})
        steps, mean, std = load_condition(paths, metric_col, smooth_w)
        if steps is None:
            # print(f"  [略過] {label}：無有效資料")
            continue
        ax.plot(steps, mean,
                label=label,
                color=style["color"],
                linestyle=style["ls"],
                linewidth=style["lw"])
        ax.fill_between(steps,
                         mean - std,
                         mean + std,
                         alpha=0.18,
                         color=style["color"])

    # 外觀設定
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Timesteps", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: f"{x/1e6:.1f}M" if x >= 1e6 else f"{int(x/1e3)}K"))
    ax.grid(axis="y", alpha=0.3, linestyle=":")

    # 每個子圖各自一個小圖例框，釘在右上角 → 單獨截任一格都認得出各線是哪個做法
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="upper right", fontsize=8, frameon=True)

def save_figure(fig, name):
    path = os.path.join(OUTPUT_DIR, f"{name}.{FIG_FORMAT}")
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    print(f"  已儲存：{path}")

# ================================================================
# 主程式：生成 td_error_abs 圖
# ================================================================

def main():
    print("=== 開始繪圖 ===\n")

    # ──────────────────────────────────────────────────
    # td_error_abs（1/8 到 4/8 並列）
    # ──────────────────────────────────────────────────
    print("[ td_error_abs ]")
    fig2, (bx1, bx2, bx3, bx4) = plt.subplots(1, 4, figsize=(19, 4), sharey=True)
    fig2.suptitle("TD Error Absolute under Attack", fontsize=14, fontweight="bold", y=1.05)

    print("  載入 1/8 惡意資料...")
    plot_metric(bx1, DATA_1_MALICIOUS, METRIC_TD, SMOOTH_WINDOW, title="1 Malicious (12.5%)")
    bx1.set_ylabel("TD Error (abs)", fontsize=11)

    print("  載入 2/8 惡意資料...")
    plot_metric(bx2, DATA_2_MALICIOUS, METRIC_TD, SMOOTH_WINDOW, title="2 Malicious (25%)")

    print("  載入 3/8 惡意資料...")
    plot_metric(bx3, DATA_3_MALICIOUS, METRIC_TD, SMOOTH_WINDOW, title="3 Malicious (37.5%)")
    
    print("  載入 4/8 惡意資料...")
    plot_metric(bx4, DATA_4_MALICIOUS, METRIC_TD, SMOOTH_WINDOW, title="4 Malicious (50%)")

    # 圖例改為「每個子圖各自一個」（已在 plot_metric 內畫），不再用共用圖例
    # 上方多留一段空白，讓右上角的圖例框落在曲線上方、不壓到線（sharey 會同步到四格）
    bx1.set_ylim(top=bx1.get_ylim()[1] * 1.22)

    fig2.tight_layout()
    save_figure(fig2, "fig2_td_error_abs_all")
    plt.close(fig2)

    print("\n=== 完成 ===")
    print(f"圖片已存至：{os.path.abspath(OUTPUT_DIR)}/")

if __name__ == "__main__":
    main()