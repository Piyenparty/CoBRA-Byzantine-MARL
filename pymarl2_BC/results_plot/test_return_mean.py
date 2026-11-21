"""
多 seed 實驗結果繪圖腳本
論文用：test_return_mean，1/8 到 4/8 惡意比例對比
========================================================
【使用方式】
1. 修改下方「只需修改這個區塊」中的路徑
2. 執行：python test_return_mean.py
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
METRIC_RETURN  = "test_return_mean"

# ── 平滑設定 ─────────────────────────────────────────────────────
SMOOTH_WINDOW = 25          # 移動平均視窗大小（資料點數），調大=更平滑

# ── 顏色與樣式 ───────────────────────────────────────────────────
STYLE = {
    "No Attack":       {"color": "#2196F3", "ls": "-",  "lw": 2.0},
    "Ours (Proposed)": {"color": "#4CAF50", "ls": "-",  "lw": 2.0},
    "No Defense":      {"color": "gray",    "ls": "-",  "lw": 1.5},
}

# ── 顯示用標籤：只出現在表格標題，不影響任何路徑 ─────────────────
AGENTS  = "8 agents"

# ── 路徑前綴 ─────────────────────────────────────────────────────
BASE    = "../results/sacred/stag_hunt/qmix_env=8_adam_td_lambda"
ND_BASE = f"{BASE}/No Defense/8_agents"  
CB_BASE = f"{BASE}/test_return_mean"                      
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
OUTPUT_DIR = f"final_result/test_return_mean"   
DPI        = 300                
FIG_FORMAT = "png"               # "pdf" 或 "png"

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
# 表格：各條件「最終收斂 test_return_mean」
#   數值定義與上面實線完全一致：用同一個 load_condition（內插共同 step 軸
#   + 25 點平滑），取曲線最右端那一點；std 也取同一點（= 線圖末端陰影寬度）。
# ================================================================

# 惡意比例分組（沿用四個 DATA 字典）；欄標題用 \n 換行讓表格較窄
RATIO_GROUPS = [
    ("1 Malicious\n(12.5%)", DATA_1_MALICIOUS),
    ("2 Malicious\n(25%)",   DATA_2_MALICIOUS),
    ("3 Malicious\n(37.5%)", DATA_3_MALICIOUS),
    ("4 Malicious\n(50%)",   DATA_4_MALICIOUS),
]
# 方法列顯示順序（只列出實際有資料的）
TABLE_METHOD_ORDER = ["No Attack", "Ours (Proposed)", "No Defense", "Biscotti", "BlockDFL"]

def _count_valid(paths):
    """數這組有幾個 seed 真的讀到資料（顯示 n=）。"""
    n = 0
    for p in paths:
        try:
            _, vals = load_metric(p, METRIC_RETURN)
            if len(vals) > 0:
                n += 1
        except Exception:
            pass
    return n

def plot_final_table(name="fig3_final_return_table"):
    """畫出最終收斂 test_return_mean 表格（數值 = 實線末端），存成 png。"""
    col_titles = [t for t, _ in RATIO_GROUPS]
    results = {}   # results[method][col] = (mean_end, std_end, n) 或 None

    for col, (title, data_dict) in enumerate(RATIO_GROUPS):
        print(f"  [ {title.replace(chr(10), ' ')} ]")
        for method, paths in data_dict.items():
            results.setdefault(method, [None] * len(RATIO_GROUPS))
            steps, mean, std = load_condition(paths, METRIC_RETURN, SMOOTH_WINDOW)
            if steps is not None:
                results[method][col] = (float(mean[-1]), float(std[-1]), _count_valid(paths))
                m, s, n = results[method][col]
                print(f"      {method:<16} {m:7.2f} ± {s:5.2f}  (n={n})")
            else:
                print(f"      {method:<16}   —（無資料）")

    # 依 TABLE_METHOD_ORDER 排序，只保留有資料的；未列到的方法補在後面
    methods = [m for m in TABLE_METHOD_ORDER
               if m in results and any(v is not None for v in results[m])]
    methods += [m for m in results
                if m not in TABLE_METHOD_ORDER and any(v is not None for v in results[m])]
    if not methods:
        print("  [表格] 無有效資料，略過")
        return

    cell_text = []
    for m in methods:
        row = []
        for col in range(len(RATIO_GROUPS)):
            agg = results[m][col]
            row.append("—" if agg is None else f"{agg[0]:.2f} ± {agg[1]:.2f}")
        cell_text.append(row)

    fig, ax = plt.subplots(figsize=(1.6 + 2.0 * len(RATIO_GROUPS),
                                    0.6 + 0.55 * len(methods)))
    ax.axis("off")
    ax.set_title(f"Final Converged Test Return Mean  ({AGENTS}, curve endpoint)",
                 fontsize=12, fontweight="bold", pad=14)

    table = ax.table(cellText=cell_text, rowLabels=methods, colLabels=col_titles,
                     cellLoc="center", rowLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.0, 1.8)

    for (r, c), cell in table.get_celld().items():
        if r == 0:                       # 欄標題列
            cell.set_facecolor("#37474F")
            cell.set_text_props(color="white", fontweight="bold")
        elif c == -1:                    # 列標題（方法名），套 STYLE 配色
            color = STYLE.get(methods[r - 1], {}).get("color", "#607D8B")
            cell.set_facecolor(color)
            cell.set_text_props(color="white", fontweight="bold")
        else:                            # 資料格：斑馬紋
            cell.set_facecolor("#F5F5F5" if r % 2 else "#FFFFFF")
        cell.set_edgecolor("#B0BEC5")

    save_figure(fig, name)
    plt.close(fig)

# ================================================================
# 主程式：生成 test_return_mean 曲線圖與收斂表格
# ================================================================

def main():
    print("=== 開始繪圖 ===\n")

    # ──────────────────────────────────────────────────
    # 圖 1：test_return_mean（1/8 到 4/8 並列）
    # ──────────────────────────────────────────────────
    print("[ 圖 1 ] test_return_mean")
    # 開啟 1 列 4 欄的畫布
    fig1, (ax1, ax2, ax3, ax4) = plt.subplots(1, 4, figsize=(19, 4), sharey=True)
    fig1.suptitle("Test Return Mean under Attack", fontsize=14, fontweight="bold", y=1.05)

    print("  載入 1/8 惡意資料...")
    plot_metric(ax1, DATA_1_MALICIOUS, METRIC_RETURN, SMOOTH_WINDOW, title="1 Malicious (12.5%)")
    ax1.set_ylabel("Test Return Mean", fontsize=11)

    print("  載入 2/8 惡意資料...")
    plot_metric(ax2, DATA_2_MALICIOUS, METRIC_RETURN, SMOOTH_WINDOW, title="2 Malicious (25%)")

    print("  載入 3/8 惡意資料...")
    plot_metric(ax3, DATA_3_MALICIOUS, METRIC_RETURN, SMOOTH_WINDOW, title="3 Malicious (37.5%)")
    
    print("  載入 4/8 惡意資料...")
    plot_metric(ax4, DATA_4_MALICIOUS, METRIC_RETURN, SMOOTH_WINDOW, title="4 Malicious (50%)")

    # 圖例改為「每個子圖各自一個」（已在 plot_metric 內畫），不再用共用圖例
    # 上方多留一段空白，讓右上角的圖例框落在曲線上方、不壓到線（sharey 會同步到四格）
    ax1.set_ylim(top=ax1.get_ylim()[1] * 1.22)

    fig1.tight_layout()
    save_figure(fig1, "fig1_test_return_mean_all")
    plt.close(fig1)

    # ──────────────────────────────────────────────────
    # 圖 2：最終收斂 test_return_mean 表格（數值 = 實線末端）
    # ──────────────────────────────────────────────────
    print("\n[ 圖 2 ] 最終收斂 test_return_mean 表格")
    plot_final_table()

    print("\n=== 完成 ===")
    print(f"圖片已存至：{os.path.abspath(OUTPUT_DIR)}/")

if __name__ == "__main__":
    main()