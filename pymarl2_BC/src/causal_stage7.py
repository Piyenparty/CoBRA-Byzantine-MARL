"""Reuse Stage 6 ranking and compute paired Seed-level Stage 7 summaries."""

from statistics import mean, stdev

from causal_stage6 import candidate_counts, generation_metrics, ranking_metrics, ratio
from run_causal_stage6 import plan_event


def top1_plan(event):
    plan = plan_event(event)
    plan["rankings"] = {s: plan["rankings"][s] for s in ("A", "B")}
    plan["selected"] = {s: {1: order[:1]} for s, order in plan["rankings"].items()}
    plan["tier1_targets"] = sorted({i for order in plan["rankings"].values() for i in order[:1]})
    del plan["random_ranking_seed"], plan["random_algorithm"]
    return plan


def aggregate_generation(records):
    keys = candidate_counts({"candidate_ids": [], "eligible_ids": []}, set(), set())
    counts = {key: sum(row["generation"][key] for row in records) for key in keys}
    return {**generation_metrics(counts),
            "eligible_candidate_recall": ratio(counts["eligible_malicious_count"], counts["malicious_population"])}


def paired_summary(records):
    pairs = [tuple(row["hits"][s] for s in ("A", "B")) for row in records]
    deltas = [b - a for a, b in pairs]
    random_hits = sum(row["ranking"]["A"]["random_expected_hits"] for row in records)
    metrics = {}
    for strategy in ("A", "B"):
        rows = [row["ranking"][strategy] for row in records]
        keys = ("malicious_selected", "benign_selected", "selected_count", "auditable_population",
                "malicious_population", "benign_population", "oracle_max_hits", "random_expected_hits")
        metrics[strategy] = ranking_metrics({key: sum(row[key] for row in rows) for key in keys})
    return {"n": len(pairs), "both_hit": pairs.count((1, 1)), "a_only": pairs.count((1, 0)),
            "b_only": pairs.count((0, 1)), "neither_hit": pairs.count((0, 0)),
            "paired_difference": mean(deltas) if deltas else None,
            "paired_difference_sample_sd": stdev(deltas) if len(deltas) > 1 else None,
            "expected_random_top1_hit_rate": ratio(random_hits, len(pairs)),
            "strategies": metrics}
