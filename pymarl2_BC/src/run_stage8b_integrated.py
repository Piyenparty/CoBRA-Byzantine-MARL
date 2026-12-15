"""CoBRA Stage 8B: full-checkout smoke/freeze/short pilot runner.

REQUIRES complete local CoBRA repository including Bridge/HDBSCAN. No work on
import. Pilot is short Stage-7-style QMIX submission capture, NOT full training.
Do not execute pilot until local Stage 1-7 training seed audit is complete.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

from causal_stage8 import build_plans
from causal_stage8b import plan_events, evaluate_events, aggregate

SRC = Path(__file__).resolve().parent
REPO = SRC.parents[1]
SOURCE_FILES = (
    'causal_stage5.py', 'causal_stage6.py', 'causal_stage7.py',
    'causal_stage8.py', 'causal_stage8b.py', 'causal_intervention.py',
    'run_causal_stage5.py', 'run_causal_stage6.py', 'run_causal_stage7.py',
    'run_stage8b_integrated.py', 'learners/nq_learner.py',
    'config/default.yaml', 'config/algs/qmix.yaml', 'config/envs/stag_hunt.yaml',
)
STAGE7_SHA = '413a647165c1358a0737a1723ea7e3d7dbbdbb78'
STAGE7_PROTOCOL_RELATIVE = 'pymarl2_BC/results/stage7/causal_stage7_protocol.json'
STAGE7_PROTOCOL_SHA256 = '99a0edcdb00f7617c8d814c864f0dfc03612fecbee596874b5adbe315eb32783'
STAGE7_BRIDGE_PATH = 'pymarl2_BC/src/learners/bc_bridge.py'
STAGE7_FILTER_PATH = 'biscotti/DistSys/our_defense_aggregator.py'
STAGE7_BRIDGE_SHA256 = 'dba515520cfd1399506fa9dac46be4d19a79bba52b537552e44e1600a0dba2ea'
STAGE7_FILTER_SHA256 = '74cdb2e77fc22b4edad22447211cb5dcff5fc9606ef905a945f8819515a23510'


def _git(*args):
    return subprocess.check_output(['git', *args], cwd=REPO, text=True).strip()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _stage7_expected_source_hashes():
    """Read the published Stage 7 source manifest, verifying its original bytes."""
    path = REPO / STAGE7_PROTOCOL_RELATIVE
    if not path.is_file():
        raise FileNotFoundError(f'Missing published Stage 7 protocol: {path}')
    raw = path.read_bytes()
    actual_sha = _sha(raw)
    if actual_sha != STAGE7_PROTOCOL_SHA256:
        raise ValueError(f'Stage 7 protocol bytes mismatch: {actual_sha} != {STAGE7_PROTOCOL_SHA256}')
    expected = json.loads(raw).get('source_sha256')
    if not isinstance(expected, dict) or not expected:
        raise ValueError('Stage 7 protocol lacks source_sha256 manifest')
    pinned = {STAGE7_BRIDGE_PATH: STAGE7_BRIDGE_SHA256,
              STAGE7_FILTER_PATH: STAGE7_FILTER_SHA256}
    for relative, required_sha in pinned.items():
        if expected.get(relative) != required_sha:
            raise ValueError(f'Stage 7 protocol {relative} differs from original pinned SHA256')
    return expected


def _source_hashes():
    """Fail closed if ANY Stage 7 source or Stage 8 planner dependency differs.

    This protects the off-Git Bridge/HDBSCAN as well as the QMIX/attack/Env
    sources recorded in the original Stage 7 frozen protocol. Historical
    observations with a diagnostics-only filter fork require independent
    equivalence evidence; they are not automatically accepted for a new pilot.
    """
    frozen_stage7 = _stage7_expected_source_hashes()
    paths = set(frozen_stage7)
    paths.update(f'pymarl2_BC/src/{relative}' for relative in SOURCE_FILES)
    result = {}
    for relative in sorted(paths):
        path = REPO / relative
        if not path.is_file():
            raise FileNotFoundError(f'Required Stage 8B source missing: {relative}')
        result[relative] = _sha(path.read_bytes())
    for relative, expected_sha in sorted(frozen_stage7.items()):
        if result[relative] != expected_sha:
            raise ValueError(
                f'Stage 7 original source mismatch: {relative}: '
                f'{result[relative]} != {expected_sha}. '
                'Do not freeze a new pilot until original code or a separately '
                'reviewed controlled-equivalence protocol is established.'
            )
    return result


def _runtime_versions():
    """The actual runtime used at freeze and pilot, not imported model state."""
    return {'python': sys.version.split()[0], 'torch': version('torch'),
            'numpy': version('numpy'), 'sklearn': version('scikit-learn')}


def _json_new(path, value):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write('\n')


def _csv_new(path, records):
    if not records:
        return False
    with path.open('x', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0].keys())
        writer.writeheader()
        for record in records:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                             for k, v in record.items()})
    return True


def _mapping(raw):
    if not 2 <= len(raw) <= 4:
        raise ValueError('pilot must contain 2-4 preset seeds')
    result = {}
    for item in raw:
        seed_str, agent_str = item.split(':', 1)
        seed, agent = int(seed_str), int(agent_str)
        if seed in result or agent not in range(8):
            raise ValueError('duplicate seed or agent id outside 0..7')
        result[seed] = agent
    return result


def _reviewed_manifest(path):
    raw = path.read_bytes()
    data = json.loads(raw)
    if data.get('verified_all_stage1_to_stage7') is not True:
        raise ValueError('Stage 1-7 historical training seeds not independently reviewed')
    if not data.get('reviewed_sources') or not isinstance(data.get('used_training_seeds'), list):
        raise ValueError('missing historical seed evidence')
    used = data['used_training_seeds']
    if any(type(i) is not int for i in used) or len(used) != len(set(used)):
        raise ValueError('invalid historical seed list')
    return used, _sha(raw)


def freeze(args):
    used, manifest_sha = _reviewed_manifest(args.used_seeds_file)
    mapping = _mapping(args.mapping)
    if set(used) & set(mapping):
        raise ValueError('training seeds overlap with audited historical seeds')
    if _git('status', '--porcelain'):
        raise ValueError('commit tested code before protocol freeze; git working tree dirty')
    if _git('branch', '--show-current') != 'research/stage8-candidate-coverage':
        raise ValueError('freeze only on Stage 8 research branch')
    payload = {
        'schema': 'stage8b-verified-seed-pilot-v1',
        'stage7_reference_sha': STAGE7_SHA,
        'source_commit_sha': _git('rev-parse', 'HEAD'),
        'branch': _git('branch', '--show-current'),
        'source_hashes': _source_hashes(),
        'historical_manifest_sha256': manifest_sha,
        'used_seeds_file': str(args.used_seeds_file),
        'seed_mapping': {str(k): v for k, v in mapping.items()},
        'config': {'env': 'stag_hunt', 'algorithm': 'QMIX', 'agents': 8, 'actions': 6,
                   'episode_limit': 200, 'warmup': 40, 'replay_episodes': 8, 'batch_size': 2,
                   'cpu_threads': 1, 'attack_mode': 'advanced', 'direction': 'sgn',
                   'radius_multiplier': 1.5, 'noise': False, 'one_malicious_agent': True},
        'audit_budgets': [1, 2],
        'strategies': ['S0', 'S1', 'S2_e1', 'S2_e2', 'S3'],
        'reference_rule': 'accepted leave-one-out median, as in Stage 7',
        'random_rule': 'SHA256-derived per (seed, submission ID) via Stage 8 planner',
        'statistical_unit': 'training seed, one submission per seed',
        'runtime': _runtime_versions(),
        'failure_policy': 'preserve all failures; never replace seeds; incomplete primary estimates flagged',
        'tier1_enabled': False,
        'claim_level': 'exploratory short warmup pilot, not detection recall/FPR',
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    path = args.output_dir / 'stage8b_frozen_protocol.json'
    _json_new(path, payload)
    print('Frozen protocol SHA256:', _sha(path.read_bytes()))


def _capture(seed, agent, protocol_hash):
    import torch
    from run_causal_stage5 import scan
    from run_causal_stage6 import plan_event
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    options = SimpleNamespace(warmup=40, replay_episodes=8, batch_size=2,
                              checkpoint=None, k=[0], eval_episodes=1,
                              causal_probe_traitor_id=agent)
    budget = {'audit_budget': {'max_triggered_targets_per_seed': 1,
                               'max_nontriggered_controls_per_seed': 1}}
    event, context = scan(options, seed, budget, protocol_hash)
    event['audit_plan'] = plan_event(event)
    observable_plan = build_plans(event)
    return event, context, observable_plan


def smoke(args):
    # Smoke only, never included in pilot denominator.
    args.output_dir.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    try:
        event, context, plan = _capture(args.seed, args.agent_id, 'stage8b-smoke-not-scored')
        captured = context[-1].attack_stats['traitor_ids']
        if captured != [args.agent_id]:
            raise AssertionError('captured attack identity does not match smoke specification')
        outcome = {'status': 'PASS', 'smoke_not_scored': True,
                   'seed': args.seed, 'malicious_agent_id': args.agent_id,
                   'submission_id': event['submission_id'],
                   'selected': {s: p['selected'] for s, p in plan['plans'].items()},
                   'submitted_q_hash': event['submitted_q']['sha256'],
                   'original_decision_hash': event['original_decision_hash'],
                   'hdbscan_diagnostics': event['original_hdbscan'],
                   'scan_and_planning_wall_seconds': perf_counter() - started}
    except Exception as exc:
        outcome = {'status': 'FAILED', 'smoke_not_scored': True,
                   'seed': args.seed, 'error': f'{type(exc).__name__}: {exc}'}
    _json_new(args.output_dir / 'stage8b_smoke_result.json', outcome)
    if outcome['status'] != 'PASS':
        raise RuntimeError(outcome['error'])
    print('Real short capture smoke PASS', outcome['submission_id'])


def pilot(args):
    raw = args.frozen_protocol.read_bytes()
    frozen = json.loads(raw)
    if frozen.get('schema') != 'stage8b-verified-seed-pilot-v1':
        raise ValueError('invalid frozen pilot protocol')
    if frozen['source_commit_sha'] != _git('rev-parse', 'HEAD'):
        raise ValueError('HEAD differs from frozen commit')
    if _runtime_versions() != frozen['runtime']:
        raise ValueError('Python/PyTorch/NumPy/scikit-learn versions differ from frozen protocol')
    if _source_hashes() != frozen['source_hashes']:
        raise ValueError('source files differ from frozen protocol')
    if _git('status', '--porcelain'):
        raise ValueError('working tree dirty since protocol freeze')
    reviewed_path = Path(frozen['used_seeds_file'])
    if not reviewed_path.is_file() or _sha(reviewed_path.read_bytes()) != frozen['historical_manifest_sha256']:
        raise ValueError('historical seed manifest missing or changed after freeze')
    used, _ = _reviewed_manifest(reviewed_path)
    mapping = {int(k): v for k, v in frozen['seed_mapping'].items()}
    if set(used) & set(mapping):
        raise ValueError('pilot seeds now overlap reviewed historical seeds')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir / 'stage8b_frozen_protocol.json').open('xb') as f:
        f.write(raw)
    events, plans, failures, timing, contexts = [], [], [], [], []
    protocol_hash = _sha(raw)
    for seed, agent in mapping.items():
        started = perf_counter()
        try:
            event, context, plan = _capture(seed, agent, protocol_hash)
            events.append(event)
            plans.append(plan)
            contexts.append((event, context, agent))
            timing.append({'seed': seed, 'submission_id': event['submission_id'],
                           'full_scan_planning_seconds': perf_counter() - started,
                           'planner_only_seconds': plan['planning_seconds'],
                           'hdbscan_seconds': event.get('timing', {}).get('hdbscan_seconds'),
                           'reference_and_trigger_seconds': event.get('timing', {}).get('extra_tier0_seconds')})
        except Exception as exc:
            failures.append({'seed': seed, 'phase': 'capture_or_planning',
                             'error': f'{type(exc).__name__}: {exc}'})
    _json_new(args.output_dir / 'stage8b_submission_events.json',
              {'protocol_hash': protocol_hash, 'events': events})
    ranking = [{'seed': p['seed'], 'submission_id': p['submission_id'], 'strategy': s,
                'candidate_pool': x['candidate_pool'], 'ranking': x['ranking'],
                'top1': x['selected'][1], 'top2': x['selected'][2]}
               for p in plans for s, x in p['plans'].items()]
    _csv_new(args.output_dir / 'stage8b_candidate_ranking.csv', ranking)
    _json_new(args.output_dir / 'stage8b_prelabel_manifest.json',
              {'protocol_sha256': protocol_hash,
               'event_sha256': _sha((args.output_dir / 'stage8b_submission_events.json').read_bytes()),
               'ranking_sha256': (_sha((args.output_dir / 'stage8b_candidate_ranking.csv').read_bytes())
                                  if ranking else None),
               'seed_failures': failures, 'label_access_after_this_manifest': True})
    # Ground truth is first accessed only AFTER the ranking manifest is committed to disk.
    truths = {}
    for event, context, agent in contexts:
        actual = context[-1].attack_stats.get('traitor_ids')
        if actual != [agent]:
            failures.append({'seed': event['seed'], 'phase': 'identity_verification',
                             'error': 'observed malicious agent differs from frozen protocol'})
        else:
            truths[(event['seed'], event['submission_id'])] = actual
    filtered = [e for e in events if (e['seed'], e['submission_id']) in truths]
    scored = evaluate_events(plan_events(filtered), truths) if filtered else []
    from causal_stage8b import aggregate
    summary = aggregate(scored) if scored else {'strategy_by_budget': [], 'seed_paired_differences': []}
    _csv_new(args.output_dir / 'stage8b_seed_summary.csv', scored)
    _csv_new(args.output_dir / 'stage8b_strategy_comparison.csv', summary['strategy_by_budget'])
    _csv_new(args.output_dir / 'stage8b_seed_paired_comparison.csv', summary['seed_paired_differences'])
    summary.update({'schema': 'stage8b-pilot-v1', 'source_commit_sha': frozen['source_commit_sha'],
                    'protocol_sha256': protocol_hash, 'planned_seeds': list(mapping),
                    'successful_seeds': sorted(truths.keys()),
                    'failures': failures, 'planned_seed_count': len(mapping),
                    'completed_seed_count': len(truths),
                    'complete_primary_estimate_valid': len(truths) == len(mapping) and not failures,
                    'causal_features_measured': False, 'classification_fpr_measured': False})
    _json_new(args.output_dir / 'stage8b_summary.json', summary)
    _json_new(args.output_dir / 'stage8b_cost_summary.json',
              {'timing': timing, 'tier1_seconds': None,
               'note': 'No Tier1, per-strategy causal audit cost unavailable; planning is shared.'})
    _json_new(args.output_dir / 'stage8b_data_manifest.json',
              {'source_sha256': frozen['source_hashes'],
               'result_sha256': {p.name: _sha(p.read_bytes()) for p in args.output_dir.iterdir() if p.is_file()},
               'new_real_qmix_pilot': len(truths) > 0})
    print('Completed', len(truths), '/', len(mapping), 'new seed events; failures:', len(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest='command', required=True)
    f = command.add_parser('freeze')
    f.add_argument('--mapping', nargs='+', required=True, metavar='SEED:AGENT')
    f.add_argument('--used-seeds-file', type=Path, required=True)
    f.add_argument('--output-dir', type=Path, required=True)
    s = command.add_parser('smoke')
    s.add_argument('--seed', type=int, required=True)
    s.add_argument('--agent-id', type=int, choices=range(8), required=True)
    s.add_argument('--output-dir', type=Path, required=True)
    p = command.add_parser('pilot')
    p.add_argument('--frozen-protocol', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    {'freeze': freeze, 'smoke': smoke, 'pilot': pilot}[args.command](args)


if __name__ == '__main__':
    main()
