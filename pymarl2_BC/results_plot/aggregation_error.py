"""
Theorem 2 驗證（Timestep 版）：Hybrid 防禦前後比較圖
N=8 agents，5 個惡意比例子圖

與 theorem2.py 唯一差別：x 軸從 episode 換成「環境步數 timestep」。
  - detection_log.csv 只有 episode 欄、沒有 timestep；
    改用同層 info.json 的 (episode, episode_T) 內插換算成 timestep。
  - y 軸（聚合誤差 ratio_vec）完全不變。
  - 目的：防禦讓 episode 變短，用 episode 軸會兩條線一長一短；
    改用固定的 timestep 預算 (t_max) 後，所有 run 都落在同一 [0, t_max]，可公平比。

原 theorem2.py 保留不動；本檔輸出到 final_result/theorem2_timestep/ 以免覆蓋。

產出 5 個檔案：
  theorem2_no_defense.png  - r1 (No defense) + Thm1 上界
  theorem2_cobra.png       - r2 (CoBRA)      + Thm2 上界
  theorem2.png             - 四條線合圖
  theorem2_actual.png      - 只有兩條實際線（mean ± std 陰影，多 seed 支援）
  theorem2_table.png       - 防禦效果統計表
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # 只存檔、不彈出視窗（headless 後端）
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ── 路徑設定 ─────────────────────────────────────────────────
BASE    = "../results/sacred/stag_hunt/qmix_env=8_adam_td_lambda"
ND_BASE = f"{BASE}/No Defense/8_agents"
CB_BASE = f"{BASE}/aggregation_error"
SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "final_result/aggregation_error")
os.makedirs(SAVE_DIR, exist_ok=True)

N = 8


POISON_RADIUS_C = 1.5

F_COLORS = {
    1: "#1f77b4",  # 藍
    2: "#ff7f0e",  # 橘
    3: "#2ca02c",  # 綠
    4: "#d62728",  # 紅
}

STYLE = {
    "No Defense":      {"color": "gray",    "lw": 1.5},
    "Ours (Proposed)": {"color": "#4CAF50", "lw": 2.0},
}

ENTRIES = {
   1: (
       [
        f"{ND_BASE}/12.5/51/detection_log.csv",
        f"{ND_BASE}/12.5/80/detection_log.csv", 
        ],

       [
        f"{CB_BASE}/12.5/34/detection_log.csv",
        f"{CB_BASE}/12.5/7/detection_log.csv"
        ],
   ),
   2: (
       [
        f"{ND_BASE}/25/52/detection_log.csv",
        f"{ND_BASE}/25/16/detection_log.csv",
        f"{ND_BASE}/25/67/detection_log.csv"
        ],
       
       [
        f"{CB_BASE}/25/14/detection_log.csv",
        f"{CB_BASE}/25/11/detection_log.csv",
        f"{CB_BASE}/25/5/detection_log.csv"
        ],
    ),
    3: (
        [
        f"{ND_BASE}/37.5/53/detection_log.csv", 
        f"{ND_BASE}/37.5/86/detection_log.csv", 
        f"{ND_BASE}/37.5/83/detection_log.csv",
        f"{ND_BASE}/37.5/82/detection_log.csv", 
        ],

        [
        f"{CB_BASE}/37.5/15/detection_log.csv",
        f"{CB_BASE}/37.5/2/detection_log.csv",
        ],
    ),
    4: (
        [
        f"{ND_BASE}/50/54/detection_log.csv", 
        f"{ND_BASE}/50/53/detection_log.csv",
        f"{ND_BASE}/50/83/detection_log.csv", 
        f"{ND_BASE}/50/84/detection_log.csv",
        ],

        [
        f"{CB_BASE}/50/6/detection_log.csv",
        f"{CB_BASE}/50/49/detection_log.csv",  
        ],
    ),
}


# ─────────────────────────────────────────────────────────────


def _episode_to_timestep(csv_path, episodes):
    """用同層 info.json 的 (episode, episode_T) 把 episode 陣列換算成環境步數 timestep。

    info.json 不存在 / 空（如被 OOM 的 run）/ 缺 key → 回傳 None，
    呼叫端 fallback 回 episode 軸並印警告（不讓整張圖爆掉）。
    """
    info_path = os.path.join(os.path.dirname(csv_path), "info.json")
    try:
        with open(info_path, "r", encoding="utf-8") as f:
            d = json.load(f)
        ep  = np.asarray(d["episode"], dtype=float)
        epT = np.asarray(d["episode_T"], dtype=float)
        if len(ep) == 0 or len(epT) == 0 or len(ep) != len(epT):
            raise ValueError("episode/episode_T 空或長度不符")
        # np.interp 需要 x 遞增；episode 本就單調遞增
        return np.interp(np.asarray(episodes, dtype=float), ep, epT)
    except Exception as e:
        print(f"  [warn] 無法由 info.json 換算 timestep（改用 episode 軸）: {info_path} ({e})")
        return None


def _smooth(arr, window):
    """移動平均，邊界用 edge 填充（與 td_error.py 相同）。"""
    arr = np.asarray(arr, dtype=float)
    if window <= 1 or len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    padded = np.pad(arr, (window // 2, window - 1 - window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _drop_old_runs(df):
    """若 CSV 含多次重跑的資料（episode 中途歸零），只保留最後一次完整跑的數據。"""
    ep = df["episode"].values
    last_reset = 0
    for i in range(1, len(ep)):
        if ep[i] < ep[i - 1]:
            last_reset = i
    if last_reset > 0:
        df = df.iloc[last_reset:].reset_index(drop=True)
    return df


def _load_ratio_raw(csv_path):
    """讀取單一 CSV，回傳 (x_array, ratio_vec_array)；x 為 timestep（換算失敗時 fallback episode）。
    失敗回傳 (None, None)。"""
    try:
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip()
    except FileNotFoundError:
        print(f"  [skip] 找不到 {csv_path}")
        return None, None

    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = _drop_old_runs(df)

    if "ratio_vec" in df.columns:
        y = df["ratio_vec"]
    elif "agg_error" in df.columns and "D_max" in df.columns:
        y = df["agg_error"] / df["D_max"].replace(0, float("nan"))
    else:
        return None, None

    episodes = df["episode"].values.astype(float)
    x = _episode_to_timestep(csv_path, episodes)
    if x is None:
        x = episodes  # fallback：episode 軸
    return x, y.values.astype(float)


def load_r1(csv_path):
    """No Defense CSV → (x Series, r1 Series)，供 Figures 1-3 使用。x 為 timestep。"""
    x, r = _load_ratio_raw(csv_path)
    if x is None:
        return None, None
    return pd.Series(x), pd.Series(r)


def load_r2_rho(csv_path):
    """CoBRA CSV → (x, r2, rho_M, rho_H)，供 Figures 1-3 使用。x 為 timestep。"""
    try:
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip()
    except FileNotFoundError:
        print(f"  [skip] 找不到 {csv_path}")
        return None, None, None, None

    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = _drop_old_runs(df)

    if "ratio_vec" not in df.columns or "rho_M" not in df.columns:
        print(f"  [skip] CoBRA CSV 缺少 ratio_vec / rho_M: {csv_path}")
        return None, None, None, None

    rho_H = df["rho_H"] if "rho_H" in df.columns else None
    episodes = df["episode"].values.astype(float)
    x = _episode_to_timestep(csv_path, episodes)
    if x is None:
        x = episodes  # fallback：episode 軸
    return pd.Series(x), df["ratio_vec"], df["rho_M"], rho_H


def load_multi_r(csv_paths):
    """
    讀取多個 seed 的 CSV，對齊到共同 timestep 軸，
    套用 adaptive 平滑（window = max(1, n_pts // 10)，與數據密度相符），
    回傳 (common_timesteps, mean, std)。
    若只有一個 seed，std 為全零。
    """
    all_eps, all_vals = [], []
    for path in csv_paths:
        x, r = _load_ratio_raw(path)
        if x is not None:
            all_eps.append(x)
            all_vals.append(r)

    if not all_vals:
        return None, None, None

    ep_min  = max(e[0]  for e in all_eps)
    ep_max  = min(e[-1] for e in all_eps)
    n_pts   = min(len(e) for e in all_eps)
    common  = np.linspace(ep_min, ep_max, n_pts)
    # Adaptive window：data 很稀疏時不要過度平滑
    sw = max(1, n_pts // 10)

    interp_vals = []
    for eps, vals in zip(all_eps, all_vals):
        v = np.interp(common, eps, vals)
        interp_vals.append(_smooth(v, sw))

    arr  = np.array(interp_vals)
    mean = arr.mean(axis=0)
    std  = arr.std(axis=0)
    return common, mean, std


def _style_ax(ax, pct, y_top):
    ax.set_title(f"Malicious ratio {pct:.1f}%", fontweight="bold")
    ax.set_xlabel("Timesteps")
    ax.set_ylabel(r"$|Q_{\mathrm{agg}} - Q_{\mathrm{clean}}|\;/\;D_{\max}$")
    ax.legend(fontsize=12, loc="upper right")
    ax.grid(alpha=0.3, linestyle=":")
    ax.set_xlim(left=0)
    ax.set_ylim(0, y_top)
    # x 軸以 K / M 顯示環境步數（與 td_error.py 一致）
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: f"{x/1e6:.1f}M" if x >= 1e6 else f"{int(x/1e3)}K"))


def plot():
    entries = sorted(ENTRIES.items())
    n_cols  = len(entries)

    # ── 預先載入 Figures 1-3 所需資料（取每個 list 的第一個 CSV）──
    data = {}
    for f, (nd_paths, cb_paths) in entries:
        h   = N - f
        pct = f / N * 100
        thm1 = (h ** 0.5 / N) + POISON_RADIUS_C * (f / N)

        ep1, r1 = load_r1(nd_paths[0])

        ep2 = r2 = avg_rho_M = avg_rho_H = thm2 = None
        if cb_paths:
            ep2, r2, rho_M_s, rho_H_s = load_r2_rho(cb_paths[0])
            if rho_M_s is not None:
                avg_rho_M = float(rho_M_s.mean())
                thm2      = (h ** 0.5 / N) + POISON_RADIUS_C * avg_rho_M * (f / N)
                if rho_H_s is not None:
                    avg_rho_H = float(rho_H_s.mean())

        data[f] = dict(pct=pct, h=h, thm1=thm1, thm2=thm2,
                       ep1=ep1, r1=r1, ep2=ep2, r2=r2,
                       avg_rho_M=avg_rho_M, avg_rho_H=avg_rho_H)

        if avg_rho_M is not None:
            rho_H_str = f"{avg_rho_H:.4f}" if avg_rho_H is not None else "N/A"
            print(f"f/N={pct:.1f}%  ρM={avg_rho_M:.4f}  ρH={rho_H_str}  "
                  f"Thm1={thm1:.3f}  Thm2={thm2:.3f}")
        else:
            print(f"f/N={pct:.1f}%  [僅 Thm1 + r1]  Thm1={thm1:.3f}")

    # ── 共同 y 上限：讓四個比例的子圖共用同一個 y 軸，可直接比較聚合誤差 ──
    #   取「所有比例中最大的上限」當共同上限，順序無關、不會切到任何線。
    TOP1 = max(d['thm1'] for d in data.values()) * 1.12
    TOP2 = max((d['thm2'] if d['thm2'] is not None else d['thm1'])
               for d in data.values()) * 1.12
    TOP3 = max(max(d['thm1'], d['thm2'] if d['thm2'] is not None else 0.0)
               for d in data.values()) * 1.12

    # ── Figure 1: No Defense（r1 + Thm1 上界）────────────────
    fig1, axes1 = plt.subplots(1, n_cols, figsize=(7 * n_cols, 5.5), sharey=True)
    if n_cols == 1:
        axes1 = [axes1]

    for ax, (f, d) in zip(axes1, data.items()):
        c = F_COLORS[f]
        ax.axhline(y=d['thm1'], color="dimgray", linestyle="--", linewidth=2.0,
                   label=fr"Thm1 bound = {d['thm1']:.3f}")
        if d['ep1'] is not None:
            ax.plot(d['ep1'], d['r1'], color=c, alpha=0.75, linewidth=1.2,
                    label=r"$r_1$  (No defense)")
        _style_ax(ax, d['pct'], TOP1)

    fig1.tight_layout()
    p1 = os.path.join(SAVE_DIR, "theorem2_no_defense.png")
    fig1.savefig(p1, dpi=300, bbox_inches="tight")
    print(f"\n-> 已儲存：{p1}")
    plt.close('all')   # 只存檔不顯示

    # ── Figure 2: CoBRA（r2 + Thm2 上界）────────────────────
    fig2, axes2 = plt.subplots(1, n_cols, figsize=(7 * n_cols, 5.5), sharey=True)
    if n_cols == 1:
        axes2 = [axes2]

    for ax, (f, d) in zip(axes2, data.items()):
        c = F_COLORS[f]
        if d['thm2'] is not None:
            ax.axhline(y=d['thm2'], color="dimgray", linestyle="--", linewidth=2.0,
                       label=fr"Thm2 bound = {d['thm2']:.3f}")
        if d['ep2'] is not None:
            ax.plot(d['ep2'], d['r2'], color=c, alpha=0.85, linewidth=1.8,
                    label=r"$r_2$  (CoBRA defense)")
        _style_ax(ax, d['pct'], TOP2)

    fig2.tight_layout()
    p2 = os.path.join(SAVE_DIR, "theorem2_cobra.png")
    fig2.savefig(p2, dpi=300, bbox_inches="tight")
    print(f"-> 已儲存：{p2}")
    plt.close('all')   # 只存檔不顯示

    # ── Figure 3: 四條線合圖 ──────────────────────────────────
    fig3, axes3 = plt.subplots(1, n_cols, figsize=(7 * n_cols, 5.5), sharey=True)
    if n_cols == 1:
        axes3 = [axes3]

    for ax, (f, d) in zip(axes3, data.items()):
        ax.axhline(y=d['thm1'], color="red", linestyle="--", linewidth=2.0,
                   label=fr"Thm1 bound = {d['thm1']:.3f}")
        if d['ep1'] is not None:
            ax.plot(d['ep1'], d['r1'], color="royalblue", alpha=0.65, linewidth=1.0,
                    label=r"$r_1$  (No defense)")
        if d['thm2'] is not None:
            ax.axhline(y=d['thm2'], color="orange", linestyle="--", linewidth=2.0,
                       label=fr"Thm2 bound = {d['thm2']:.3f}")
        if d['ep2'] is not None:
            ax.plot(d['ep2'], d['r2'], color="green", alpha=0.85, linewidth=1.8,
                    label=r"$r_2$  (CoBRA defense)")
        _style_ax(ax, d['pct'], TOP3)

    fig3.tight_layout()
    p3 = os.path.join(SAVE_DIR, "theorem2.png")
    fig3.savefig(p3, dpi=300, bbox_inches="tight")
    print(f"-> 已儲存：{p3}")
    plt.close('all')   # 只存檔不顯示

    # ── Figure 4: 實際運作對比（mean ± std 陰影，顏色同 td_error.py）──
    fig4, axes4 = plt.subplots(1, n_cols, figsize=(7 * n_cols, 5.5), sharey=True)
    if n_cols == 1:
        axes4 = [axes4]

    nd_style  = STYLE["No Defense"]
    our_style = STYLE["Ours (Proposed)"]

    # 先載入全部並算「共同 y 上限」（涵蓋所有比例的 mean+std），順序無關不切線
    fig4_cache, fig4_top = [], 0.0
    for f, (nd_paths, cb_paths) in entries:
        pct = f / N * 100
        eps_nd, mean_nd, std_nd = load_multi_r(nd_paths)
        eps_cb = mean_cb = std_cb = None
        if cb_paths:
            eps_cb, mean_cb, std_cb = load_multi_r(cb_paths)
        yv = []
        if eps_nd is not None:
            yv.extend((mean_nd + std_nd).tolist())
        if eps_cb is not None:
            yv.extend((mean_cb + std_cb).tolist())
        if yv:
            fig4_top = max(fig4_top, max(yv))
        fig4_cache.append((pct, eps_nd, mean_nd, std_nd, eps_cb, mean_cb, std_cb))
    fig4_top = fig4_top * 1.12 if fig4_top > 0 else 1.0

    for ax, (pct, eps_nd, mean_nd, std_nd, eps_cb, mean_cb, std_cb) in zip(axes4, fig4_cache):
        if eps_nd is not None:
            ax.plot(eps_nd, mean_nd,
                    color=nd_style["color"], linewidth=nd_style["lw"],
                    linestyle="-", label="No Defense")
            ax.fill_between(eps_nd,
                            mean_nd - std_nd, mean_nd + std_nd,
                            alpha=0.18, color=nd_style["color"])
        if eps_cb is not None:
            ax.plot(eps_cb, mean_cb,
                    color=our_style["color"], linewidth=our_style["lw"],
                    linestyle="-", label="Ours (Proposed)")
            ax.fill_between(eps_cb,
                            mean_cb - std_cb, mean_cb + std_cb,
                            alpha=0.18, color=our_style["color"])
        _style_ax(ax, pct, fig4_top)

    fig4.tight_layout()
    p4 = os.path.join(SAVE_DIR, "theorem2_actual.png")
    fig4.savefig(p4, dpi=300, bbox_inches="tight")
    print(f"-> 已儲存：{p4}")
    plt.close('all')   # 只存檔不顯示

    # ── Figure 5: 防禦效果統計表 ──────────────────────────────
    rows = []
    for f, d in data.items():
        if d['avg_rho_M'] is not None:
            det  = f"{(1 - d['avg_rho_M']) * 100:.1f}%"
            esc  = f"{d['avg_rho_M'] * 100:.1f}%"
            hon  = f"{d['avg_rho_H'] * 100:.1f}%"  if d['avg_rho_H'] is not None else "N/A"
            fa   = f"{(1 - d['avg_rho_H']) * 100:.1f}%" if d['avg_rho_H'] is not None else "N/A"
            rows.append([f"{d['pct']:.1f}%", det, esc, hon, fa])

    if rows:
        col_labels = ["惡意比例\nf/N",
                      "惡意偵測率\n1−ρM",
                      "惡意逃脫率\nρM",
                      "誠實保留率\nρH",
                      "誠實誤判率\n1−ρH"]
        fig5, ax5 = plt.subplots(figsize=(11, len(rows) * 0.7 + 1.8))
        ax5.axis("off")
        tbl = ax5.table(cellText=rows, colLabels=col_labels,
                        cellLoc="center", loc="center")
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(11)
        tbl.scale(1.2, 2.0)
        ax5.set_title("CoBRA 防禦效果統計", fontweight="bold", fontsize=13, pad=20)
        fig5.tight_layout()
        p5 = os.path.join(SAVE_DIR, "theorem2_table.png")
        fig5.savefig(p5, dpi=300, bbox_inches="tight")
        print(f"-> 已儲存：{p5}")
        plt.close('all')   # 只存檔不顯示


if __name__ == "__main__":
    plot()
