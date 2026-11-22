"""Stage 6 ranking and separate, retrospective research metrics."""

from hashlib import sha256
from math import comb, isfinite
from random import Random
from statistics import mean, stdev

from causal_stage5 import select_audit_candidates

STRATEGIES = ("A", "B", "C")
BUDGETS = (1, 2)
RANDOM_SALT = "cobra-stage6-random-v1"


def observable_plan(seed, submission_id, diagnostics, accepted, agents):
    """Input rows contain (agent ID, reference status, Q-vector L2) only."""
    rows = {target: (status, distance) for target, status, distance in agents}
    original = select_audit_candidates(diagnostics, accepted)
    candidates = original["candidates"]
    excluded = {}
    for target in candidates:
        status, distance = rows[target]
        if status != "available":
            excluded[target] = "reference_unavailable"
        elif distance is None or not isfinite(distance):
            excluded[target] = "missing_or_nonfinite_q_distance"
    eligible = [target for target in candidates if target not in excluded]
    random_seed = int.from_bytes(sha256(f"{RANDOM_SALT}:{seed}:{submission_id}".encode()).digest(), "big")
    random_order = sorted(eligible)
    Random(random_seed).shuffle(random_order)
    rankings = {
        "A": eligible,
        "B": sorted(eligible, key=lambda target: (-rows[target][1], target)),
        "C": random_order,
    }
    selected = {strategy: {k: order[:k] for k in BUDGETS} for strategy, order in rankings.items()}
    return {
        "candidate_ids": candidates, "eligible_ids": sorted(eligible), "excluded": excluded,
        "stage5_original_top1": original["selected_triggered"],
        "stage5_original_executable_top1": [i for i in original["selected_triggered"]
                                           if rows[i][0] == "available"],
        "rankings": rankings, "selected": selected, "random_ranking_seed": str(random_seed),
        "random_algorithm": "CPython random.Random(int).shuffle on ascending eligible IDs (MT19937)",
        "tier1_targets": sorted({target for order in rankings.values() for target in order[:max(BUDGETS)]}),
    }


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def candidate_counts(plan, truth, population):
    candidates = set(plan["candidate_ids"])
    return {
        "candidate_malicious": len(candidates & truth), "candidate_benign": len(candidates - truth),
        "malicious_population": len(truth), "benign_population": len(population - truth),
        "candidate_count": len(candidates), "population": len(population),
        "eligible_candidate_count": len(plan["eligible_ids"]),
        "eligible_malicious_count": len(set(plan["eligible_ids"]) & truth),
    }


def generation_metrics(counts):
    return {**counts, "candidate_recall": ratio(counts["candidate_malicious"], counts["malicious_population"]),
            "candidate_precision": ratio(counts["candidate_malicious"], counts["candidate_count"]),
            "candidate_fpr": ratio(counts["candidate_benign"], counts["benign_population"]),
            "trigger_rate": ratio(counts["candidate_count"], counts["population"])}


def evaluate_ranking(plan, truth, population, auditable_count):
    """Run only after publishing the observable ranking manifest."""
    n = len(plan["eligible_ids"])
    m = len(set(plan["eligible_ids"]) & truth)
    result = []
    for strategy, selections in plan["selected"].items():
        for budget, targets in selections.items():
            k = len(targets)
            hits = len(set(targets) & truth)
            result.append(ranking_metrics({
                "strategy": strategy, "budget": budget, "selected_ids": targets, "selected_count": k,
                "malicious_selected": hits, "benign_selected": k - hits, "any_hit": int(hits > 0),
                "malicious_population": len(truth), "benign_population": len(population - truth),
                "auditable_population": auditable_count, "oracle_max_hits": min(m, k),
                "random_expected_hits": k * m / n if n else 0.0,
                "random_expected_any_hit": 1 - comb(n - m, k) / comb(n, k) if n else None,
            }))
    return result


def ranking_metrics(row):
    return {**row, "audited_malicious_recall": ratio(row["malicious_selected"], row["malicious_population"]),
            "precision": ratio(row["malicious_selected"], row["selected_count"]),
            "benign_audit_burden": ratio(row["benign_selected"], row["benign_population"]),
            "audit_reduction": (1 - row["selected_count"] / row["auditable_population"]
                                if row["auditable_population"] else None),
            "oracle_upper_recall": ratio(row["oracle_max_hits"], row["malicious_population"]),
            "random_expected_recall": ratio(row["random_expected_hits"], row["malicious_population"])}


def summarize_comparisons(rows):
    summary = []
    for strategy in STRATEGIES:
        for budget in BUDGETS:
            group = [row for row in rows if (row["strategy"], row["budget"]) == (strategy, budget)]
            sums = {key: sum(row[key] for row in group) for key in (
                "selected_count", "malicious_selected", "benign_selected", "any_hit",
                "malicious_population", "benign_population", "auditable_population",
                "oracle_max_hits", "random_expected_hits",
            )}
            summary.append({**ranking_metrics(sums), "strategy": strategy, "budget": budget,
                            "seed_count": len(group), "seed_any_hit_rate": mean(row["any_hit"] for row in group),
                            "mean_random_expected_any_hit": mean(row["random_expected_any_hit"] or 0 for row in group),
                            "across_seed": {
                                key: {"n": len(values), "mean": mean(values) if values else None,
                                      "sample_sd": stdev(values) if len(values) > 1 else None}
                                for key in ("audited_malicious_recall", "precision", "benign_audit_burden",
                                            "audit_reduction", "standalone_tier1_seconds")
                                for values in [[row[key] for row in group if row[key] is not None]]
                            }})
    return summary


def audit_unique(plan, audit):
    return {target: audit(target) for target in plan["tier1_targets"]}
