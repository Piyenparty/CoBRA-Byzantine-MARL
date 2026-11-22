import copy
import json
import tempfile
import unittest
from pathlib import Path

import torch

from causal_stage5 import evidence_hash, reference_median
from causal_stage6 import audit_unique, evaluate_ranking
from run_causal_probe import ROOT
from run_causal_stage5 import write_json
from run_causal_stage6 import plan_event


class RankingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT.parent / "results/causal_stage5_events.json"
        cls.events = json.loads(path.read_text(encoding="utf-8"))["events"]

    def test_reproduce_original_stage5_and_prefixes(self):
        for event in self.events:
            plan = plan_event(event)
            self.assertEqual(plan["candidate_ids"], event["selection"]["candidates"])
            self.assertEqual(plan["stage5_original_top1"], event["selection"]["selected_triggered"])
            for ranks in plan["selected"].values():
                self.assertEqual(ranks[1], ranks[2][:1])
            for order in plan["rankings"].values():
                self.assertEqual(sorted(order), plan["eligible_ids"])

    def test_tier0_independence_and_rng_isolation(self):
        import random
        state = random.getstate()
        before = copy.deepcopy(self.events[0])
        plan = plan_event(self.events[0])
        self.assertEqual(before, self.events[0])
        altered = copy.deepcopy(before)
        altered["attack_stats"] = {"traitor_ids": [3]}
        altered["research_evaluation"]["FN"] = 0
        for row in altered["agents"]:
            row.update(ground_truth="opposite", shadow_causal_metrics={"return": -99})
        self.assertEqual(plan, plan_event(altered))
        self.assertEqual(state, random.getstate())

    def test_distance_primary_and_id_only_exact_tie(self):
        event = copy.deepcopy(self.events[0])
        for row in event["agents"]:
            row["mean_q_vector_l2"] = 1.0
        self.assertEqual(plan_event(event)["rankings"]["B"], list(range(8)))
        event["agents"][7]["mean_q_vector_l2"] = 1.000001
        self.assertEqual(plan_event(event)["rankings"]["B"][0], 7)
        for row in event["agents"]:
            row["mean_q_vector_l2"] = 10 - row["target_agent_id"]
        self.assertEqual(plan_event(event)["rankings"]["B"], list(range(8)))
        distances = [row["mean_q_vector_l2"] for row in event["agents"]][::-1]
        for row, distance in zip(event["agents"], distances):
            row["mean_q_vector_l2"] = distance
        self.assertEqual(plan_event(event)["rankings"]["B"], list(range(7, -1, -1)))

    def test_invalid_distance_reference_and_empty(self):
        event = copy.deepcopy(self.events[0])
        for target, value in enumerate((float("nan"), float("inf"), None)):
            event["agents"][target]["mean_q_vector_l2"] = value
        event["agents"][3]["reference_status"] = "reference_unavailable"
        plan = plan_event(event)
        self.assertEqual(set(plan["excluded"]), {0, 1, 2, 3})
        self.assertEqual(plan["stage5_original_top1"], [0])
        self.assertEqual(plan["selected"]["A"][1], [4])
        for row in event["agents"]:
            row["reference_status"] = "reference_unavailable"
        plan = plan_event(event)
        self.assertEqual(plan["tier1_targets"], [])
        self.assertIsNone(evaluate_ranking(plan, {1}, set(range(8)), 0)[0]["precision"])
        event["original_hdbscan"].update(clusters=[], noise_agent_ids=[], safe_reference_ids=[])
        self.assertEqual(plan_event(event)["candidate_ids"], [])

    def test_union_once_and_reference_leave_one_out(self):
        plan = plan_event(self.events[0])
        calls = []
        result = audit_unique(plan, calls.append)
        self.assertEqual(calls, sorted({i for picks in plan["selected"].values() for i in picks[2]}))
        self.assertEqual(list(result), calls)
        refs, median = reference_median(torch.tensor([[[[1.], [9.], [3.]]]]), [0, 1, 2], 1)
        self.assertEqual(refs, [0, 2])
        self.assertEqual(median.item(), 2.0)

    def test_uniform_random_expectation_and_oracle_ceiling(self):
        plan = plan_event(self.events[0])
        rows = evaluate_ranking(plan, {1}, set(range(8)), 8)
        for row in rows:
            self.assertEqual(row["random_expected_any_hit"], row["budget"] / 8)
            self.assertEqual(row["oracle_max_hits"], 1)

    def test_hash_and_exclusive_writes(self):
        data = {"z": 1, "a": [2, 3]}
        self.assertEqual(evidence_hash(data), evidence_hash(dict(reversed(list(data.items())))))
        self.assertNotEqual(evidence_hash(data), evidence_hash({**data, "z": 2}))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "immutable.json"
            write_json(path, data)
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                write_json(path, {"changed": True})
            self.assertEqual(before, path.read_bytes())


if __name__ == "__main__":
    unittest.main()
