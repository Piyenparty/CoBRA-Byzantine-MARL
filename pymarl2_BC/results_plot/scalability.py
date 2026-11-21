"""
可擴展性測試：Test Return Mean vs. 系統規模 N
================================================================
1 列 4 欄，每格對應一個惡意比例（12.5 / 25 / 37.5 / 50%）。
每格畫 No Defense 與 CoBRA 兩條線（mean ± 1 std 陰影），
X 軸為節點數 N = 8/16/32/64（log2 尺度，但刻度顯示成一般數字）。

風格比照 fig1_test_return_mean_all.png / fig2_td_error_abs_all.png：
白底、淡灰虛線 grid、粗體標題、去掉上右邊框。

執行：python scalability.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ================================================================
# 【設定區】
# ================================================================

# ── 配色與線型（沿用 td_error.py 的 STYLE）────────────────────────
STYLE = {
    "No Defense": {"color": "gray",    "ls": "-", "lw": 1.5},
    "CoBRA":      {"color": "#4CAF50", "ls": "-", "lw": 2.0},
}

N_VALUES = [8, 16, 32, 64]          # 節點數
RATIOS   = [12.5, 25, 37.5, 50]     # 惡意比例（%）

# ── 資料：RAW[N][method][ratio] = (mean, std) ────────────────────
RAW = {
    8: {
        "No Defense": {12.5: (34.2500, 1.5000), 25: (31.1250, 0.9186),
                       37.5: (29.6205, 1.7941), 50: (23.7500, 1.1180)},
        "CoBRA":      {12.5: (35.9375, 1.5562), 25: (34.6875, 0.9057),
                       37.5: (34.5000, 0.7289), 50: (34.0000, 1.7162)},
    },
    16: {
        "No Defense": {12.5: (31.1250, 1.1792), 25: (24.4375, 1.8687),
                       37.5: (21.8750, 2.3133), 50: (22.6250, 0.7016)},
        "CoBRA":      {12.5: (38.0625, 1.0155), 25: (38.8125, 0.9561),
                       37.5: (38.8125, 0.9561), 50: (38.9375, 0.9601)},
    },
    32: {
        "No Defense": {12.5: (35.6250, 0.7395), 25: (31.0625, 2.3848),
                       37.5: (22.0000, 2.5357), 50: (19.5625, 1.2437)},
        "CoBRA":      {12.5: (40.0000, 0.0000), 25: (39.9375, 0.1250),
                       37.5: (39.8125, 0.2500), 50: (39.3750, 0.3953)},
    },
    64: {
        "No Defense": {12.5: (35.0000, 0.9479), 25: (30.5625, 2.0482),
                       37.5: (27.7500, 1.1075), 50: (27.5000, 4.6199)},
        "CoBRA":      {12.5: (39.9375, 0.1250), 25: (39.8750, 0.1531),
                       37.5: (36.0000, 1.1592), 50: (38.1250, 0.8149)},
    },
}

# ── 圖片輸出 ─────────────────────────────────────────────────────
OUTPUT_DIR = "final_result/Scalability"
OUT_NAME   = "fig_scalability_test_return_mean"
DPI        = 300
FIG_FORMAT = "png"
Y_LIM      = (0, 42)
CAPSIZE    = 4          # error bar 端帽長度（±1 std 用線段表示，不畫陰影面積）

# ================================================================
# 以下不需修改
# ================================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)


def series(method, ratio):
    """回傳某方法在某惡意比例下，隨 N 變化的 (means, stds)。"""
    means = np.array([RAW[n][method][ratio][0] for n in N_VALUES], dtype=float)
    stds  = np.array([RAW[n][method][ratio][1] for n in N_VALUES], dtype=float)
    return means, stds


def main():
    print("=== 可擴展性測試繪圖 ===\n")

    fig, axes = plt.subplots(1, len(RATIOS), figsize=(22, 5))
    # fig.suptitle("Test Return Mean vs. System Scale (N)",
    #              fontsize=15, fontweight="bold", y=1.02)

    x = np.array(N_VALUES, dtype=float)

    for idx, (ax, ratio) in enumerate(zip(axes, RATIOS)):
        for method in ("No Defense", "CoBRA"):
            st = STYLE[method]
            means, stds = series(method, ratio)

            # 折線 + 每個點的 ±1 std error bar（帶端帽的線段，非陰影面積）
            ax.errorbar(x, means, yerr=stds,
                        label=method,
                        color=st["color"], linestyle=st["ls"], linewidth=st["lw"],
                        marker="o", markersize=6,
                        capsize=CAPSIZE, capthick=1.2, elinewidth=1.2)

            print(f"  [{ratio:g}%] {method:<11} " +
                  "  ".join(f"N={n}:{m:.2f}±{s:.2f}"
                            for n, m, s in zip(N_VALUES, means, stds)))
        print()

        # ── X 軸：log2 尺度但刻度顯示一般數字（8/16/32/64）──
        ax.set_xscale("log", base=2)
        ax.set_xticks(N_VALUES)
        ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.minorticks_off()
        ax.set_xlim(x.min() * 0.85, x.max() * 1.15)

        # ── 外觀（比照 fig1 / fig2）──
        ax.set_title(f"Malicious ratio {ratio:g}%", fontsize=12, fontweight="bold")
        ax.set_xlabel("Number of Agents (N)", fontsize=11)
        ax.set_ylim(*Y_LIM)
        ax.grid(axis="y", alpha=0.3, linestyle=":")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if idx == 0:                                  # 只有最左邊顯示 y 標籤與圖例
            ax.set_ylabel("Test Return Mean", fontsize=11)
            ax.legend(loc="lower right", fontsize=10, frameon=True)

    fig.tight_layout()
    out = os.path.join(OUTPUT_DIR, f"{OUT_NAME}.{FIG_FORMAT}")
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"已儲存：{os.path.abspath(out)}")
    print("=== 完成 ===")


if __name__ == "__main__":
    main()
