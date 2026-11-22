"""Plot Stage 6 per-seed hits, measured costs and Tier 1 observations."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def draw(summary, evidence, directory):
    rows = summary["per_seed_comparisons"]
    seeds = [row["seed"] for row in summary["seeds"]]
    fig, axes = plt.subplots(2, len(seeds), figsize=(12, 7), squeeze=False, layout="constrained")
    for index, seed in enumerate(seeds):
        for row_index, budget in enumerate((1, 2)):
            ax = axes[row_index][index]
            points = [r for r in rows if r["seed"] == seed and r["budget"] == budget]
            ax.bar([r["strategy"] for r in points], [r["malicious_selected"] for r in points])
            expected = points[0]["random_expected_any_hit"]
            if expected is not None:
                ax.axhline(expected, color="C1", ls="--", label="Uniform P(hit)")
            ax.axhline(points[0]["oracle_max_hits"], color="0.5", ls=":", label="Candidate ceiling")
            ax.set(title=f"Seed {seed} · Top-{budget}", ylabel="Malicious targets", ylim=(0, 1.15))
    axes[0][0].legend(fontsize=8)
    with (directory / "causal_stage6_hits.png").open("xb") as f:
        fig.savefig(f, format="png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for seed in seeds:
        points = [r for r in rows if r["seed"] == seed]
        axes[0].plot(range(len(points)), [r["standalone_tier1_seconds"] for r in points],
                     marker="o", ls="none", label=str(seed))
    axes[0].set(xticks=range(6), xticklabels=["A1", "A2", "B1", "B2", "C1", "C2"],
                ylabel="Seconds", title="Allocated from measured target times")
    axes[0].legend(title="Training seed")
    truths = {row["seed"]: set(row["posthoc_malicious_ids"]) for row in summary["seeds"]}
    for row in evidence["audits"]:
        seed, target = row["training_seed"], row["target_agent_id"]
        x, y = row["first_update"]["q_tot_difference"], row["first_update"]["parameter_l2_difference"]
        axes[1].scatter(x, y, color="C3" if target in truths[seed] else "C0")
        axes[1].annotate(f"{seed}/A{target}", (x, y), fontsize=7)
    axes[1].set(xlabel="First-update Q_tot difference", ylabel="Parameter L2",
                title="Selected targets, red = malicious label")
    with (directory / "causal_stage6_cost_effect.png").open("xb") as f:
        fig.savefig(f, format="png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    files = ("summary", "tier1_evidence")
    draw(*(json.loads((args.input_dir / f"causal_stage6_{f}.json").read_text(encoding="utf-8"))
           for f in files), args.output_dir)
