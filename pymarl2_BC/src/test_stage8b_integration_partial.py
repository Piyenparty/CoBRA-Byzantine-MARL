"""Standalone Stage 8B observable planner regression; no QMIX/Bridge claims."""
import copy
import unittest

from causal_stage8 import build_plans, evaluate_plans
from causal_stage8b import event_key, plan_events, evaluate_events, aggregate


def sample_event():
    return {
        'seed': 301,
        'submission_id': 'sample-only',
        'agents': [
            {'target_agent_id': i, 'reference_status': 'available',
             'mean_q_vector_l2': d}
            for i, d in enumerate((0.1, 0.9, 0.8, 0.2))
        ],
        'audit_plan': {
            'candidate_ids': [0, 3],
            'eligible_ids': [0, 3],
            'rankings': {'B': [3, 0]},
            'selected': {'B': {1: [3]}},
        },
    }


class PartialIntegrationTests(unittest.TestCase):
    def test_s0_matches_stored_baseline(self):
        event = sample_event()
        plan = build_plans(event)
        self.assertEqual(plan['plans']['S0']['selected'][1], [3])
        self.assertEqual(plan['plans']['S0']['selected'][2], [3, 0])

    def test_expansion_recovers_untriggered(self):
        plan = build_plans(sample_event())['plans']
        self.assertEqual(plan['S1']['selected'][1], [1])
        self.assertEqual(plan['S2_e1']['selected'][1], [1])
        self.assertEqual(plan['S2_e2']['selected'][2], [1, 2])

    def test_oracle_changes_do_not_affect_plan(self):
        event = sample_event()
        original = build_plans(event)['plans']
        revised = copy.deepcopy(event)
        revised['attack_stats'] = {'traitor_ids': [0]}
        revised['ground_truth'] = [0]
        self.assertEqual(build_plans(revised)['plans'], original)

    def test_multiple_submissions_one_training_seed(self):
        first = sample_event()
        second = copy.deepcopy(first)
        second['submission_id'] = 'another-sample'
        plans = plan_events([first, second])
        self.assertEqual(len(plans), 2)
        self.assertEqual(event_key(second), (301, 'another-sample'))
        with self.assertRaises(ValueError):
            plan_events([first, first])
        scored = evaluate_events(plans, {(301, 'sample-only'): [1],
                                          (301, 'another-sample'): [2]})
        result = aggregate(scored)
        self.assertEqual(result['independent_seed_count'], 1)
        self.assertEqual(result['event_count'], 2)

    def test_empty_eligibility_and_zero_division(self):
        event = sample_event()
        for row in event['agents']:
            row['reference_status'] = 'reference_unavailable'
        event['audit_plan'] = {'candidate_ids': [], 'eligible_ids': [],
                               'rankings': {'B': []}, 'selected': {'B': {1: []}}}
        data = build_plans(event)
        scored = evaluate_plans(data, [1])
        self.assertTrue(all(r['selected_count'] == 0 for r in scored))
        self.assertTrue(all(r['candidate_coverage'] == 0 for r in scored))


if __name__ == '__main__':
    unittest.main()
