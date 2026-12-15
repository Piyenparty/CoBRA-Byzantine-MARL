"""Stage 8 observable-only candidate expansion and budgeted audit selection.

Integration target: CoBRA research/stage7-ranking-generalization, SHA 413a6471.
No QMIX training, labels, oracle metrics or HDBSCAN writes in this module.
"""
from __future__ import annotations

from hashlib import sha256
from math import isfinite
from random import Random
from time import perf_counter

RANDOM_SALT = "cobra-stage8-global-random-v1"
BUDGETS = (1, 2)
STRATEGIES = ("S0", "S1", "S2_e1", "S2_e2", "S3")


def _sorted_by_distance(ids, dist):
    return sorted(ids, key=lambda i: (-dist[i], i))


def _index_agent_data(event):
    agents = event["agents"]
    rows = {r["target_agent_id"]: r for r in agents}
    if len(rows) != len(agents):
        raise ValueError("duplicate target_agent_id")
    distances, excluded = {}, {}
    for agent_id, row in rows.items():
        value = row.get("mean_q_vector_l2")
        if row.get("reference_status") != "available":
            excluded[agent_id] = "reference_unavailable"
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
            excluded[agent_id] = "missing_or_nonfinite_q_distance"
        else:
            distances[agent_id] = float(value)
    return rows, distances, excluded


def build_plans(event, budgets=BUDGETS, expansion_budgets=(1, 2)):
    """Plan ONLY from observables; accepts stored Stage 7 audit_plan or recomputes it.

    No ground-truth/attack_stats/labels argument exists. For real CoBRA events,
    the stored Stage 7 plan is used and checked against recomputed baseline ranks.
    """
    started = perf_counter()
    if tuple(budgets) != BUDGETS or tuple(expansion_budgets) != (1, 2):
        raise ValueError("Stage 8 protocol freezes Top-K budgets (1,2) and expansion (1,2)")
    rows, distances, excluded = _index_agent_data(event)
    all_eligible = sorted(distances)
    if "audit_plan" in event:
        old = event["audit_plan"]
    else:
        # In an integrated CoBRA checkout, use the existing Stage 6 function.
        from run_causal_stage6 import plan_event
        old = plan_event(event)
    candidates = list(old["candidate_ids"])
    if len(candidates) != len(set(candidates)) or not set(candidates) <= set(rows):
        raise ValueError("invalid or duplicate original candidates")
    old_eligible = [i for i in candidates if i in distances]
    observed_old_eligible = set(old["eligible_ids"])
    if set(old_eligible) != observed_old_eligible:
        raise ValueError("Stage 7 eligible candidate list inconsistent with current observables")
    old_b = list(old["rankings"]["B"])
    if old_b != _sorted_by_distance(old_eligible, distances):
        raise ValueError("Stage 7 B ranking does not match frozen distance ordering")
    if "selected" in old:
        old_top1 = old["selected"]["B"]
        original = old_top1.get("1", old_top1.get(1))
        if original != old_b[:1]:
            raise ValueError("Stage 7 stored B Top-1 mismatch")

    global_order = _sorted_by_distance(all_eligible, distances)
    missing = [i for i in global_order if i not in set(old_eligible)]
    pool_s0 = list(old_eligible)
    pool_s1 = list(all_eligible)
    plan_defs = {
        "S0": (pool_s0, old_b),
        "S1": (pool_s1, global_order),
    }
    for k in expansion_budgets:
        new_pool = sorted(set(pool_s0).union(missing[:k]))
        plan_defs[f"S2_e{k}"] = (new_pool, _sorted_by_distance(new_pool, distances))
    rng_seed = int.from_bytes(sha256(
        f"{RANDOM_SALT}:{event['seed']}:{event['submission_id']}".encode("utf-8")
    ).digest(), "big")
    random_order = list(all_eligible)
    Random(rng_seed).shuffle(random_order)
    plan_defs["S3"] = (pool_s1, random_order)

    result = {}
    for name, (pool, ranking) in plan_defs.items():
        if len(pool) != len(set(pool)) or set(pool) != set(ranking):
            raise AssertionError("pool/ranking inconsistency")
        result[name] = {
            "strategy": name,
            "candidate_pool": pool,
            "ranking": ranking,
            "selected": {k: ranking[:k] for k in budgets},
            "available_universe_size": len(all_eligible),
            "excluded": dict(excluded),
            "candidate_source": "original_stage7" if name == "S0" else
                ("all_reference_valid" if name in ("S1", "S3") else "stage7_plus_distance_expansion"),
        }
    return {"seed": event["seed"], "submission_id": event["submission_id"],
            "plans": result, "excluded": excluded, "planning_seconds": perf_counter() - started,
            "num_agents": len(rows), "all_eligible": all_eligible,
            "original_candidate_ids": candidates,
            "original_rejected": list(event.get("original_hdbscan", {}).get("rejected", []))}


def evaluate_plans(observable_result, malicious_ids):
    """Offline evaluation ONLY. Do not call inside build_plans or a live detector.

    Audit hits and candidate inclusion are NOT detection recall or detection FPR.
    """
    truth = set(malicious_ids)
    n = observable_result["num_agents"]
    population = set(range(n))
    if not truth <= population:
        raise ValueError("malicious labels outside population")
    benign = population - truth
    results = []
    for name, plan in observable_result["plans"].items():
        pool = set(plan["candidate_pool"])
        eligible_truth = truth & set(observable_result["all_eligible"])
        result = {
            "seed": observable_result["seed"], "submission_id": observable_result["submission_id"],
            "strategy": name, "candidate_count": len(pool),
            "candidate_malicious": len(pool & truth),
            "candidate_benign": len(pool & benign),
            "candidate_coverage": len(pool & truth) / len(truth) if truth else None,
            "eligible_candidate_coverage": len(pool & eligible_truth) / len(truth) if truth else None,
            "candidate_precision": len(pool & truth) / len(pool) if pool else None,
            "benign_candidate_inclusion_rate": len(pool & benign) / len(benign) if benign else None,
            "available_universe_size": plan["available_universe_size"],
            "eligible_malicious": len(eligible_truth),
            "malicious_population": len(truth), "benign_population": len(benign),
        }
        for k, selected in plan["selected"].items():
            hits = len(set(selected) & truth)
            benign_selected = len(set(selected) & benign)
            result_k = {
                **result, "audit_budget": k, "selected_count": len(selected),
                "selected_ids": list(selected), "malicious_audited": hits,
                "benign_audited": benign_selected,
                "topk_hit": hits / len(truth) if truth else None,
                "topk_precision": hits / len(selected) if selected else None,
                "benign_audit_burden": benign_selected / len(benign) if benign else None,
                "audit_reduction": 1-len(selected)/len(observable_result["all_eligible"])
                   if observable_result["all_eligible"] else None,
                "oracle_pool_max_hit": min(len(pool & truth), k),
                "random_expected_hits_within_pool": (len(selected)*len(pool & truth)/len(pool)) if pool else 0,
            }
            results.append(result_k)
    return results
