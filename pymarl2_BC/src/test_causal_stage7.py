import copy
import json
import tempfile
import unittest
from pathlib import Path

from causal_stage6 import audit_unique, evaluate_ranking
from causal_stage7 import paired_summary, top1_plan
from learners.nq_learner import _attack_agent_ids
from run_causal_stage6 import plan_event
from run_causal_stage7 import ROOT, VALIDATION, run


class Stage7Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        archive = ROOT.parent / "results/stage6/causal_stage6_submission_events.json"
        cls.events = json.loads(archive.read_bytes())["events"]

    def test_attack_id_default_offline_online_and_validation(self):
        self.assertEqual(_attack_agent_ids(True, None, 8), [1])
        for agent in range(8):
            self.assertEqual(_attack_agent_ids(False, agent, 8), [1])
            self.assertEqual(_attack_agent_ids(True, agent, 8), [agent])
        for agent in (-1, 8, True, 1.0, "1", [1]):
            with self.assertRaises(ValueError):
                _attack_agent_ids(True, agent, 8)
        self.assertEqual(sorted(VALIDATION.values()), sorted(list(range(8)) * 2))

    def test_ranking_preserved_and_truth_independent(self):
        for original in self.events:
            expected = plan_event(original)
            event = copy.deepcopy(original)
            event["attack_stats"] = {"traitor_ids": [7]}
            for row in event["agents"]:
                row.update(ground_truth="changed", shadow_causal_metrics={"return": -1})
            plan = top1_plan(event)
            self.assertEqual(plan["eligible_ids"], expected["eligible_ids"])
            self.assertEqual(plan["candidate_ids"], expected["candidate_ids"])
            for strategy, order in plan["rankings"].items():
                self.assertEqual(order, expected["rankings"][strategy])
                self.assertEqual(plan["selected"][strategy][1], order[:1])
            calls = []
            audit_unique(plan, calls.append)
            self.assertEqual(calls, sorted({i for p in plan["selected"].values() for i in p[1]}))

    def test_ineligible_empty_and_denominators(self):
        event = copy.deepcopy(self.events[0])
        for row in event["agents"]:
            row["mean_q_vector_l2"] = float("inf")
        event["agents"][1]["reference_status"] = "reference_unavailable"
        plan = top1_plan(event)
        self.assertEqual(plan["excluded"][1], "reference_unavailable")
        self.assertEqual(plan["tier1_targets"], [])
        ranks = {r["strategy"]: r for r in evaluate_ranking(plan, {1}, set(range(8)), 7)}
        summary = paired_summary([{"ranking": ranks, "hits": {"A": 0, "B": 0}}])
        self.assertEqual(summary["neither_hit"], 1)
        self.assertEqual(summary["expected_random_top1_hit_rate"], 0)
        self.assertIsNone(summary["strategies"]["A"]["precision"])
        self.assertIsNone(paired_summary([])["paired_difference"])

    def test_existing_run_directory_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileExistsError):
                run(Path(directory), {}, "test")
