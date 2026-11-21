"""Render descriptive Stage 5 plots from saved audit and event JSON."""

import argparse
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from causal_stage5 import T1, T2, T3


def draw(events_data, tier1, deep, directory):
    events, summary = events_data["events"], events_data["summary"]
    agents = [row for event in events for row in event["agents"]]
    seeds = [e["seed"] for e in events]
    detail = f"Validation seeds {seeds}, {len(events)} submissions, {len(agents)} agent occurrences"

    def save(fig, name, title):
        fig.suptitle(f"{title}\n{detail}")
        with (directory / f"{name}.png").open("xb") as file:
            fig.savefig(file, format="png", dpi=160)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    reasons = (T1, T2, T3)
    candidates = [sum(t in r["shadow_trigger_reasons"] for r in agents) for t in reasons]
    submissions = [sum(any(t in r["shadow_trigger_reasons"] for r in e["agents"]) for e in events) for t in reasons]
    ax.bar([x - 0.17 for x in range(3)], submissions, width=0.34, label="Submissions")
    ax.bar([x + 0.17 for x in range(3)], candidates, width=0.34, label="Candidate occurrences")
    ax.set(xticks=range(3), xticklabels=["T1 Noise anchor", "T2 Size auto-pass", "T3 Deviant noncompact"],
           ylabel="Count")
    ax.legend()
    save(fig, "01_trigger_distribution", "Original-decision events triggering audit")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, field, label in zip(axes, ("mean_q_vector_l2", "original_deviation"),
                               ("Mean Q-vector L2 to candidate median", "Original deviation (members only)")):
        for group, triggered in enumerate((False, True)):
            for index, seed in enumerate(seeds):
                values = [r[field] for r in agents if r["training_seed"] == seed
                          and r["shadow_triggered"] == triggered and r[field] is not None]
                ax.scatter([group + 0.09 * index] * len(values), values, alpha=0.7,
                           color=f"C{index}", label=seed if group == 0 else None)
        ax.set(xticks=[0.09, 1.09], xticklabels=["Untriggered", "Triggered"], ylabel=label)
    axes[0].legend(title="Training seed")
    save(fig, "02_triggered_q_distance", "Tier 0 observable statistics by trigger status")

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    rates = [summary[k] for k in ("candidate_precision", "candidate_recall", "candidate_fpr", "trigger_rate")]
    labels = ["Precision", "Recall", "Benign audit rate", "Trigger rate"]
    for i, rate in enumerate(rates):
        if rate is None:
            ax.text(i, 0, "N/A", ha="center")
        else:
            ax.bar(i, rate * 100)
            ax.text(i, rate * 100, f"{rate:.1%}", ha="center", va="bottom")
    ax.set(xticks=range(len(labels)), xticklabels=labels, ylim=(0, 112), ylabel="%")
    save(fig, "03_candidate_metrics", "Audit candidate metrics, simulation labels after selection")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for row in tier1:
        role = row["selection_role"]
        x = int(role == "triggered")
        label = f"{row['training_seed']}/A{row['target_agent_id']}"
        for ax, key in zip(axes, ("q_tot_difference", "parameter_l2_difference")):
            ax.scatter(x, row["first_update"][key], color=f"C{seeds.index(row['training_seed'])}")
            ax.annotate(label, (x, row["first_update"][key]), fontsize=7)
    for row in deep:
        x = int(row["selection_role"] == "triggered") + 0.13 * (row["K"] > 0)
        y = row["shadow_causal_metrics"]["delta_return"]
        axes[2].scatter(x, y, marker="s" if row["K"] else "o",
                        color=f"C{seeds.index(row['training_seed'])}")
    for ax, label in zip(axes, ("Q_tot difference", "Parameter L2", "Mean return difference")):
        ax.set(xticks=[0, 1], xticklabels=["Control", "Triggered"], ylabel=label)
    axes[2].set_title("○ K=0    □ K=5")
    save(fig, "04_value_only_effect", "Selected targets, value-only counterfactual")

    tier0_seconds = [e["timing"]["hdbscan_seconds"] + e["timing"]["extra_tier0_seconds"] for e in events]
    tier1_seconds = [r["timing"]["tier1_seconds_including_noop"] for r in tier1]
    by_target = {}
    for r in deep:
        by_target.setdefault((r["training_seed"], r["target_agent_id"]), []).append(r["timing"])
    tier2_seconds = [sum(t["evaluation_seconds"] + t["heldout_action_seconds"] for t in values)
                     + values[0]["holdout_collection_seconds"]
                     + max(t["followup_seconds_cumulative"] for t in values) for values in by_target.values()]
    costs = [tier0_seconds, tier1_seconds, tier2_seconds]
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for index, values in enumerate(costs):
        if values:
            ax.bar(index, median(values))
            ax.scatter([index] * len(values), values, color="black", s=12)
    ax.set(xticks=range(3), xticklabels=["Tier 0 / event", "Tier 1 / target", "Tier 2 / target"],
           ylabel="Elapsed seconds (log scale)", yscale="log")
    save(fig, "05_audit_cost", "Median local cost with individual observations")

    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    counts = [summary["all_eligible_targets"], summary["unique_candidates"],
              sum(r["selection_role"] == "triggered" for r in tier1),
              sum(r["selection_role"] == "control" for r in tier1), len(by_target)]
    labels = ["Eligible", "Triggered candidates", "Tier 1 triggered", "Tier 1 controls", "Tier 2 completed"]
    bars = ax.barh(labels, counts)
    ax.bar_label(bars)
    ax.set(xlabel="Agent occurrences", xlim=(0, max(counts) * 1.15))
    save(fig, "06_audit_selection", "Candidate and control paths")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = [json.loads((args.input_dir / f"causal_stage5_{key}.json").read_text(encoding="utf-8"))
            for key in ("events", "tier1", "deep_audit")]
    draw(data[0], data[1]["audits"], data[2]["records"], args.output_dir)
