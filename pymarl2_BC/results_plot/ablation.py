import json
import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams['font.family'] = 'DejaVu Sans'

# ==========================================
# 1. 定義實驗路徑 (每個格子可放多個 run 的路徑，取平均)
#    單一檔案也可以直接寫字串，會自動轉成 list
# ==========================================
experiment_paths = {
    "No Defense": {
        "12.5% Malicious": [
            "../results/sacred/stag_hunt/qmix_env=8_adam_td_lambda/No Defense/8_agents/ablation/12.5/51/info.json",
        ],
        "25% Malicious": [
            "../results/sacred/stag_hunt/qmix_env=8_adam_td_lambda/No Defense/8_agents/ablation/25/52/info.json",
        ],
        "37.5% Malicious": [
            "../results/sacred/stag_hunt/qmix_env=8_adam_td_lambda/No Defense/8_agents/ablation/37.5/3_nor/info.json",
        ],
        "50% Malicious": [
            "../results/sacred/stag_hunt/qmix_env=8_adam_td_lambda/No Defense/8_agents/ablation/50/4_nor/info.json",
        ],
    },

    "Partial Defense (Stage 1)": {
        "12.5% Malicious": [
            "../results/sacred/stag_hunt/qmix_env=8_adam_td_lambda/ablation/12.5/27/info.json",
        ],
        "25% Malicious": [
            "../results/sacred/stag_hunt/qmix_env=8_adam_td_lambda/ablation/25/2_nor/info.json",
        ],
        "37.5% Malicious": [
            "../results/sacred/stag_hunt/qmix_env=8_adam_td_lambda/ablation/37.5/3_nor/info.json",
        ],
        "50% Malicious": [
            "../results/sacred/stag_hunt/qmix_env=8_adam_td_lambda/ablation/50/20/info.json",
        ],
    },
    "Ours (Proposed)": {
        "12.5% Malicious": [
            "../results/sacred/stag_hunt/qmix_env=8_adam_td_lambda/ablation/12.5/CoBRA/34/info.json",
        ],
        "25% Malicious": [
            "../results/sacred/stag_hunt/qmix_env=8_adam_td_lambda/ablation/25/CoBRA/14/info.json",
        ],
        "37.5% Malicious": [
            "../results/sacred/stag_hunt/qmix_env=8_adam_td_lambda/ablation/37.5/CoBRA/15/info.json",
        ],
        "50% Malicious": [
            "../results/sacred/stag_hunt/qmix_env=8_adam_td_lambda/ablation/50/CoBRA/6/info.json",
        ],
    },
    "No Attack": {
        "12.5% Malicious": [
            "../results/sacred/stag_hunt/qmix_env=8_adam_td_lambda/No Attack/4/info.json",
            "../results/sacred/stag_hunt/qmix_env=8_adam_td_lambda/No Attack/5/info.json",
            "../results/sacred/stag_hunt/qmix_env=8_adam_td_lambda/No Attack/6/info.json",
        ],
        "25% Malicious": [
            "../results/sacred/stag_hunt/qmix_env=8_adam_td_lambda/No Attack/4/info.json",
            "../results/sacred/stag_hunt/qmix_env=8_adam_td_lambda/No Attack/5/info.json",
            "../results/sacred/stag_hunt/qmix_env=8_adam_td_lambda/No Attack/6/info.json",
        ],
        "37.5% Malicious": [
            "../results/sacred/stag_hunt/qmix_env=8_adam_td_lambda/No Attack/4/info.json",
            "../results/sacred/stag_hunt/qmix_env=8_adam_td_lambda/No Attack/5/info.json",
            "../results/sacred/stag_hunt/qmix_env=8_adam_td_lambda/No Attack/6/info.json",
        ],
        "50% Malicious": [
            "../results/sacred/stag_hunt/qmix_env=8_adam_td_lambda/No Attack/4/info.json",
            "../results/sacred/stag_hunt/qmix_env=8_adam_td_lambda/No Attack/5/info.json",
            "../results/sacred/stag_hunt/qmix_env=8_adam_td_lambda/No Attack/6/info.json",
        ],
    },
}

metric_key = "test_return_mean"
last_n = 5

# dict 查詢用的 key（與 experiment_paths 對應）
data_labels    = ["12.5% Malicious", "25% Malicious", "37.5% Malicious", "50% Malicious"]
# X 軸顯示用的標籤（只顯示比例）
display_labels = ["12.5%", "25%", "37.5%", "50%"]

# ==========================================
# 2. 讀取多個 run，計算跨 run 的 mean 與 std
# ==========================================
def load_run_score(path):
    if not os.path.exists(path):
        print(f"⚠️ 找不到檔案: {path}")
        return None
    with open(path, 'r') as f:
        data = json.load(f)
    if metric_key not in data or len(data[metric_key]) < last_n:
        print(f"⚠️ 數據不足 ({metric_key}): {path}")
        return None
    vals = data[metric_key][-last_n:]
    # 回傳 (該 run 的平均, 該 run 內 last_n 個測試點的標準差)
    return float(np.mean(vals)), float(np.std(vals))


extracted_means = {key: [] for key in experiment_paths}
extracted_stds  = {key: [] for key in experiment_paths}

for method_name, paths_dict in experiment_paths.items():
    for label in data_labels:
        paths = paths_dict.get(label, [])
        if isinstance(paths, str):
            paths = [paths]
        results = [r for p in paths if (r := load_run_score(p)) is not None]
        if results:
            means = [r[0] for r in results]
            extracted_means[method_name].append(float(np.mean(means)))
            if len(results) > 1:
                # 多個 run：誤差線用「跨 run」的標準差
                extracted_stds[method_name].append(float(np.std(means)))
            else:
                # 只有一個 run：誤差線改用「該 run 內 last_n 個測試點」的標準差
                extracted_stds[method_name].append(float(results[0][1]))
        else:
            extracted_means[method_name].append(0.0)
            extracted_stds[method_name].append(0.0)

methods = [
    ("No Defense",                "No Defense",                 "#C44E52"),
    ("Partial Defense (Stage 1)", "Partial Defense (Stage 1)",  "#8172B2"),
    ("Ours (Proposed)",           "Ours (Stage 1 + Stage 2)",   "#FF9933"),
    ("No Attack",                 "No Attack",                  "#FAE26D"),
]
# ==========================================
# 3. 畫長條圖
# ==========================================
x     = np.arange(len(display_labels))

# 💡 No Attack = 沒有惡意的情況，不屬於「惡意比例」這條橫軸的柱狀行列，
#    改用一條水平基準線；其餘方法照常畫柱狀圖並重新置中。
bar_methods = [m for m in methods if m[0] != "No Attack"]
width   = 0.2
offsets = [-1, 0, 1]        # 3 根柱子置中排版

fig, ax = plt.subplots(figsize=(9, 5))

for (name, display_name, color), offset in zip(bar_methods, offsets):
    ax.bar(x + offset * width, extracted_means[name], width,
           yerr=extracted_stds[name], capsize=4,
           label=display_name, color=color, edgecolor='black',
           error_kw=dict(elinewidth=1.5, ecolor='black'))

# No Attack 水平基準線（各比例的 No Attack 值本來就相同，取平均畫一條）
na_valid = [v for v in extracted_means["No Attack"] if v > 0]
if na_valid:
    na_val = float(np.mean(na_valid))
    ax.axhline(na_val, color='#C99700', linestyle='--', linewidth=2.5, zorder=5,
               label='No Attack')

ax.set_ylabel('Test reward', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(display_labels, rotation=0, ha='center', fontsize=12)
ax.tick_params(axis='y', labelsize=12)
ax.grid(axis='y', linestyle='--', alpha=0.7)
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.05), ncol=4, fontsize=12)

plt.tight_layout()

save_base_path = "/mnt/c/Users/ipc/Desktop/yu/BCIoT/CoBRA_final/pymarl2_BC/results_plot/final_result/ablation/ablation"
os.makedirs(os.path.dirname(save_base_path), exist_ok=True)
plt.savefig(f"{save_base_path}.png", dpi=300, bbox_inches='tight')
plt.savefig(f"{save_base_path}.pdf", bbox_inches='tight')
print(f"🎉 PNG: {save_base_path}.png")
print(f"🎉 PDF: {save_base_path}.pdf")
plt.show()

# ==========================================
# 4. 輸出數字表格 PNG
# ==========================================
cell_text  = []
row_labels = []
row_colors = []

for name, display_name, color in methods:
    row = []
    for i in range(len(display_labels)):
        mean = extracted_means[name][i]
        std  = extracted_stds[name][i]
        row.append(f"{mean:.2f} ± {std:.2f}")
    cell_text.append(row)
    row_labels.append(display_name)
    row_colors.append(color)

fig_t, ax_t = plt.subplots(figsize=(len(display_labels) * 2.2 + 2.5, len(methods) * 0.65 + 1.2))
ax_t.axis('off')

table = ax_t.table(
    cellText=cell_text,
    rowLabels=row_labels,
    colLabels=display_labels,
    cellLoc='center',
    loc='center',
)
table.auto_set_font_size(False)
table.set_fontsize(12)
table.scale(1.2, 1.8)

for j in range(len(display_labels)):
    table[0, j].set_facecolor('#DDDDDD')
    table[0, j].set_text_props(fontweight='bold')

for i, color in enumerate(row_colors):
    for j in range(len(display_labels)):
        table[i + 1, j].set_facecolor(color)
        table[i + 1, j].set_alpha(0.3)

plt.tight_layout()
table_path = f"{save_base_path}_table.png"
plt.savefig(table_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"🎉 Table PNG: {table_path}")