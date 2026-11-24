"""Plot five descriptive figures from stored Stage 7 Pilot data."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(run_directory):
    data = json.loads((run_directory / "causal_stage7_summary.json").read_bytes())
    rows = data["seeds"]
    output = run_directory / "figures"
    output.mkdir(exist_ok=False)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(output / f"causal_stage7_{name}.png", dpi=160)
        plt.close(fig)

    fig, ax = plt.subplots()
    totals = data["completed_seed_comparison"]
    ax.bar(["A", "B", "Uniform expectation"], [
        totals["strategies"][s]["malicious_selected"] for s in ("A", "B")
    ] + [(totals["expected_random_top1_hit_rate"] or 0) * len(rows)])
    ax.set(ylabel="Top-1 malicious hits", title=f"Paired comparison across {len(rows)} seeds")
    save(fig, "01_hits")

    labels = [f"{r['seed']} (A{r['malicious_id']})" for r in rows]
    fig, ax = plt.subplots(figsize=(11, 3.1))
    ax.imshow([[r["hits"][s] for r in rows] for s in ("A", "B")], vmin=0, vmax=1, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks([0, 1], ["Strategy A", "Strategy B"])
    for j, row in enumerate(rows):
        for i, s in enumerate(("A", "B")):
            hit = row["hits"][s]
            ax.text(j, i, hit, ha="center", va="center", color="white" if hit else "black")
    save(fig, "02_seed_matrix")

    fig, ax = plt.subplots()
    for j, (name, key) in enumerate((("Candidate", None), ("Strategy A", "A"), ("Strategy B", "B"))):
        values = [data["by_agent"][str(i)] for i in range(8)]
        counts = [v["generation"]["candidate_malicious"] if key is None else
                  v["paired"]["strategies"][key]["malicious_selected"] for v in values]
        ax.bar([i + (j-1)*0.25 for i in range(8)], counts, width=0.25, label=name)
    ax.set(xlabel="Malicious agent ID", ylabel="Seeds covered or hit", xticks=range(8), yticks=range(3))
    ax.legend()
    save(fig, "03_agent_generalization")

    fig, ax = plt.subplots(figsize=(11, 4))
    for j, (name, key) in enumerate((("Candidate", "candidate_malicious"), ("Eligible", "eligible_malicious_count"),
                                    ("A Top-1", "A"), ("B Top-1", "B"))):
        values = [r["generation"][key] if key in r["generation"] else r["hits"][key] for r in rows]
        ax.bar([i + (j-1.5)*0.2 for i in range(len(rows))], values, width=0.2, label=name)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks([0, 1])
    ax.legend()
    save(fig, "04_coverage")

    fig, ax = plt.subplots(figsize=(11, 4))
    for key, label in (("hdbscan_seconds", "HDBSCAN measured"), ("ranking_seconds", "Ranking measured"),
                       ("tier1_measured_seconds", "Tier 1 measured, unique Top-1 union")):
        points = [(i, r["cost"][key]) for i, r in enumerate(rows) if r["cost"][key]]
        ax.plot([i for i, _ in points], [t for _, t in points], "o", label=label)
    import csv
    with (run_directory / "causal_stage7_strategy_comparison.csv").open(encoding="utf-8-sig") as handle:
        timing = {(int(r["seed"]), r["strategy"]): r["tier1_allocated_seconds"] for r in csv.DictReader(handle)}
    for strategy in ("A", "B"):
        points = [(i, float(timing[r["seed"], strategy])) for i, r in enumerate(rows)
                  if timing.get((r["seed"], strategy)) and float(timing[r["seed"], strategy]) > 0]
        ax.plot([i for i, _ in points], [t for _, t in points], "x", label=f"{strategy} allocated Tier 1")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set(yscale="log", ylabel="Seconds (log scale)", title="Cost per seed, Top-1 per strategy")
    ax.legend()
    save(fig, "05_cost")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    plot(parser.parse_args().run_directory)
