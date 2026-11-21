"""Render the five descriptive figures from a saved Stage 4 result."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run_causal_stage3 import GRADIENT, OPERATIONAL, VALUE


def draw(data, output):
    runs = data["runs"]
    rows = [record for run in runs for record in run["records"]]
    replacement = [r for r in rows if r["comparison_mode"] in (OPERATIONAL, VALUE)]
    seeds = [run["seed"] for run in runs]
    targets = sorted({r["target_agent_id"] for r in rows})
    ks = sorted({r["K"] for r in rows})
    colors = {target: f"C{i}" for i, target in enumerate(targets)}
    modes = {OPERATIONAL: ("Operational", "o"), VALUE: ("Value-only", "s")}
    subtitle = f"{len(seeds)} training seeds {seeds}, {data['configuration']['eval_episodes']} paired episodes per point"

    def save(fig, name, title, detail=subtitle):
        fig.suptitle(f"{title}\n{detail}")
        fig.savefig(output / name, dpi=160)
        plt.close(fig)

    fig, axes = plt.subplots(1, len(ks), figsize=(12, 4), squeeze=False, layout="constrained", sharey=True)
    for ax, k in zip(axes[0], ks):
        for row in (r for r in replacement if r["K"] == k):
            target, seed = row["target_agent_id"], row["seed"]
            label, marker = modes[row["comparison_mode"]]
            pos = targets.index(target) + 0.18 * (seeds.index(seed) - (len(seeds) - 1) / 2)
            ax.scatter(pos + (-0.035 if label == "Operational" else 0.035), row["delta_return"],
                       color=colors[target], marker=marker, alpha=0.7)
        ax.axhline(0, color="0.7")
        ax.set(title=f"K={k}   ○ Operational   □ Value-only", ylabel="Left − right mean return",
               xticks=[i + 0.18 * (j - (len(seeds) - 1) / 2)
                       for i in range(len(targets)) for j in range(len(seeds))],
               xticklabels=[f"A{target}\n{seed}" for target in targets for seed in seeds])
    save(fig, "01_delta_by_agent_seed.png", "Causal delta by agent and training seed")

    gradient = [r for r in rows if r["comparison_mode"] == GRADIENT]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, key, label in zip(axes, ("gradient_l2_difference", "parameter_l2_difference"),
                              ("Gradient L2", "Parameter L2")):
        ax.bar(range(len(gradient)), [r[key] for r in gradient],
               color=[colors[r["target_agent_id"]] for r in gradient])
        ax.set(ylabel=label, xticks=range(len(gradient)),
               xticklabels=[f"A{r['target_agent_id']} / {r['seed']}\nK={r['K']}" for r in gradient])
    save(fig, "02_gradient_only.png", "Gradient-only control")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, key, label in zip(axes, ("parameter_l2_difference", "delta_return"),
                              ("Parameter L2", "Left − right mean return")):
        for row in (r for r in replacement if r["K"] == 0):
            _, marker = modes[row["comparison_mode"]]
            ax.scatter(row["q_value_l2_difference"], row[key], marker=marker,
                       color=colors[row["target_agent_id"]])
            if row["comparison_mode"] == VALUE:
                ax.annotate(f"A{row['target_agent_id']}/{row['seed']}",
                            (row["q_value_l2_difference"], row[key]), fontsize=7)
        ax.set(xlabel="First-update mean Q-vector L2", ylabel=label)
    save(fig, "03_q_distance_effect.png", "First update: ○ Operational   □ Value-only")

    refs = [(run["seed"], target, item) for run in runs
            for target, item in run["reference_diagnostics"].items()]
    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    ax.barh(range(len(refs)), [item["oracle_vs_hdbscan_mean_l2"]
                              if item["oracle_vs_hdbscan_mean_l2"] is not None else float("nan")
                              for _, _, item in refs],
            color=["C3" if item["candidate_malicious_ids"] else "C0" for _, _, item in refs])
    for index, (_, _, item) in enumerate(refs):
        if item["oracle_vs_hdbscan_mean_l2"] is None:
            ax.annotate("No reference", (0, index), va="center")
    ax.set(yticks=range(len(refs)),
           yticklabels=[f"{seed}/A{target}  O:{item['oracle_reference_ids']}  H:{item['hdbscan_reference_ids']}"
                        for seed, target, item in refs],
           xlabel="Oracle vs HDBSCAN leave-one-out mean Q-vector L2")
    step_counts = sorted({item["valid_steps"] for _, _, item in refs})
    details = f"Training seeds {seeds}; valid steps per comparison: {', '.join(map(str, step_counts))}"
    save(fig, "04_reference_comparison.png", "O = Oracle, H = accepted leave-one-out, red = includes attacker",
         details)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for ax, (mode, (title, _)) in zip(axes, modes.items()):
        point_labels = {}
        for row in (r for r in replacement if r["comparison_mode"] == mode):
            x, y = row["action_disagreement_rate"] * 100, row["delta_return"]
            ax.scatter(x, y, color=colors[row["target_agent_id"]], marker="o" if row["K"] == 0 else "s")
            point_labels.setdefault((x, y), []).append(f"A{row['target_agent_id']}/{row['seed']}")
        for (x, y), labels in point_labels.items():
            ax.annotate(", ".join(dict.fromkeys(labels)), (x, y), xytext=(2, 3),
                        textcoords="offset points", fontsize=6)
        ax.set(title=f"{title}: ○ K=0   □ K=5", xlabel="Greedy action disagreement (%)",
               ylabel="Left − right mean return")
        ax.axhline(0, color="0.7")
    save(fig, "05_action_return_by_k.png", "K-step action and return behavior")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    draw(json.loads(args.input.read_text(encoding="utf-8")), args.output_dir)
