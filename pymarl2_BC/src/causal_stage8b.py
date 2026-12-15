"""Stage 8B analysis helpers: independent event keys and seed-clustered paired summaries.

This module does not create predictions or use malicious labels when planning audits.
It only summarizes retrospectively labelled, frozen selections.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

from causal_stage8 import build_plans, evaluate_plans, STRATEGIES, BUDGETS


def event_key(event):
    seed = event.get('seed')
    submission = event.get('submission_id')
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError('training seed must be an integer')
    if not isinstance(submission, str) or not submission:
        raise ValueError('nonempty submission_id required')
    return seed, submission


def plan_events(events):
    """Label-free planning; never accepts truth or attack labels as an argument."""
    plans = []
    seen = set()
    for event in events:
        key = event_key(event)
        if key in seen:
            raise ValueError(f'duplicate (seed, submission_id) event: {key}')
        seen.add(key)
        plans.append(build_plans(event))
    return plans


def read_truth(path, events):
    """Require submission-specific labels whenever one seed has multiple events.

    For a one-event-per-seed archive, an explicit per-seed truth file is allowed.
    """
    keys = [event_key(e) for e in events]
    duplicates = {seed for seed, count in Counter(seed for seed, _ in keys).items() if count > 1}
    with Path(path).open(newline='', encoding='utf-8-sig') as fp:
        rows = list(csv.DictReader(fp))
    if not rows:
        raise ValueError('empty ground truth file')
    if not {'seed', 'malicious_agent_id'} <= set(rows[0]):
        raise ValueError('truth requires seed, malicious_agent_id')
    result = {}
    for r in rows:
        seed = int(r['seed'])
        sub = r.get('submission_id', '').strip()
        if seed in duplicates and not sub:
            raise ValueError('multiple events per seed require submission_id in truth')
        key = (seed, sub) if sub else seed
        if key in result:
            raise ValueError(f'duplicate ground truth row: {key}')
        ids = [int(v) for v in r['malicious_agent_id'].split(';')]
        if len(set(ids)) != len(ids):
            raise ValueError(f'duplicate malicious agent in truth row {key}')
        result[key] = ids
    labels = {}
    for seed, sub in keys:
        k = (seed, sub) if seed in duplicates or (seed, sub) in result else seed
        if k not in result:
            raise ValueError(f'missing truth row for event ({seed}, {sub})')
        labels[(seed, sub)] = result[k]
    return labels


def evaluate_events(plans, truths):
    records = []
    for plan in plans:
        k = (plan['seed'], plan['submission_id'])
        if k not in truths:
            raise ValueError(f'missing truth: {k}')
        records.extend(evaluate_plans(plan, truths[k]))
    return records


def aggregate(rows, budgets=BUDGETS, strategies=STRATEGIES):
    """Seed-level paired statistics; multiple submissions within a seed are not iid."""
    by = {(r['seed'], r['submission_id'], r['strategy'], r['audit_budget']):r for r in rows}
    events = sorted({(r['seed'], r['submission_id']) for r in rows})
    seeds = sorted({seed for seed, _ in events})
    out = []
    for strategy in strategies:
        for budget in budgets:
            subset = [by[(s, sub, strategy, budget)] for s, sub in events]
            pools = sum(r['candidate_malicious'] for r in subset)
            denom = sum(r['malicious_population'] for r in subset)
            benign = sum(r['candidate_benign'] for r in subset)
            benign_denom = sum(r['benign_population'] for r in subset)
            hit = sum(r['malicious_audited'] for r in subset)
            audit = sum(r['selected_count'] for r in subset)
            per_seed = defaultdict(list)
            for row in subset:
                per_seed[row['seed']].append(row['topk_hit'])
            seed_values = [mean(per_seed[seed]) for seed in seeds]
            out.append({
                'strategy':strategy, 'audit_budget':budget, 'event_count':len(events),
                'independent_seed_count':len(seeds), 'candidate_malicious':pools,
                'candidate_benign':benign, 'malicious_population':denom,
                'benign_population':benign_denom, 'candidate_coverage':pools/denom if denom else None,
                'benign_candidate_inclusion_rate':benign/benign_denom if benign_denom else None,
                'audited_malicious':hit, 'audited_count':audit,
                'topk_hit_rate_pooled':hit/denom if denom else None,
                'topk_hit_rate_seed_mean':mean(seed_values) if seed_values else None,
                'topk_hit_seed_sample_sd':stdev(seed_values) if len(seed_values)>1 else None,
                'benign_audit_burden':sum(r['benign_audited'] for r in subset)/benign_denom if benign_denom else None,
                'random_expected_hits_from_pool':sum(r['random_expected_hits_within_pool'] for r in subset),
            })
    paired = []
    for k in budgets:
        for left, right in [('S2_e1','S0'),('S2_e1','S1')]:
            grouped = defaultdict(list)
            for seed, sub in events:
                x = by[(seed,sub,left,k)]['topk_hit']
                y = by[(seed,sub,right,k)]['topk_hit']
                grouped[seed].append(x-y)
            vals = [mean(grouped[s]) for s in seeds]
            paired.append({'left':left,'right':right,'budget':k,
                           'n_independent_seeds':len(seeds),
                           'mean_seed_paired_difference':mean(vals) if vals else None,
                           'sample_sd':stdev(vals) if len(vals)>1 else None,
                           'note':'exploratory; no significance claim'})
    return {'strategy_by_budget':out,'seed_paired_differences':paired,
            'independent_seed_count':len(seeds),'event_count':len(events)}
