import copy
import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np
import torch

from causal_stage5 import T1, T2, T3, evidence_hash, evaluate_candidates, reference_median, select_audit_candidates, tensor_hash
from run_causal_probe import FILTER, ROOT, assert_equal
from run_causal_stage5 import SubmissionCapture, SubmissionReady


class ShadowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.development = json.loads((ROOT.parent / "results/causal_probe_stage4.json")
                                     .read_text(encoding="utf-8"))["runs"]

    def test_development_reproduction_budget_and_label_isolation(self):
        a, b = [r["hdbscan_event"] for r in self.development]
        first = select_audit_candidates(a, a["accepted"])
        self.assertEqual(first["reasons"][1], [T3])
        self.assertEqual(first["selected_triggered"], [1])
        self.assertEqual(first["selected_controls"], [0])
        self.assertGreater(len(first["candidates"]), 1)
        second = select_audit_candidates(b, b["accepted"])
        self.assertEqual(second["reasons"][1], [T1])
        self.assertEqual(second["selected_triggered"], [1])
        self.assertEqual(second["control_status"], "no_untriggered_control_available")
        self.assertNotEqual(evaluate_candidates(first["candidates"], [1], range(8)),
                            evaluate_candidates(first["candidates"], [0], range(8)))
        self.assertEqual(first, select_audit_candidates(a, a["accepted"]))

    def test_strict_thresholds_and_priority(self):
        event = {"labels": [-1, 0, 0, 1, 1, 1], "noise_agent_ids": [0], "safe_reference_ids": [0],
                 "cluster_size_threshold": 2, "deviation_threshold": 1, "compactness_threshold": 1,
                 "clusters": [{"label": 0, "size": 2, "agent_ids": [1, 2], "reason": "not_compact",
                               "deviation_score": 2, "compactness_score": 1},
                              {"label": 1, "size": 3, "agent_ids": [3, 4, 5], "reason": "size_above_threshold"}]}
        order = select_audit_candidates(event, range(6))
        self.assertEqual(order["candidates"], [0, 1, 2, 3, 4, 5])
        self.assertEqual([order["reasons"][i] for i in (0, 1, 3)], [[T1], [T3], [T2]])
        event["clusters"][0]["deviation_score"] = 1
        self.assertEqual(select_audit_candidates(event, range(6))["candidates"], [0, 3, 4, 5])

    def test_reference_preserves_all_accepted_and_fails_closed(self):
        q = torch.tensor([[[[0.], [100.], [4.]]]])
        refs, median = reference_median(q, [0, 1, 2], 2)
        self.assertEqual(refs, [0, 1])
        self.assertEqual(median.item(), 50)
        self.assertIsNone(reference_median(q, [2], 2)[1])
        q[..., 1, :] = torch.nan
        self.assertIsNone(reference_median(q, [0, 1, 2], 2)[1])

    def test_hash_is_stable_and_detects_change(self):
        x = {"b": 2, "a": [1., 2.]}
        self.assertEqual(evidence_hash(x), evidence_hash({"a": x["a"], "b": 2}))
        altered = copy.deepcopy(x)
        altered["a"][0] = 3.
        self.assertNotEqual(evidence_hash(x), evidence_hash(altered))
        self.assertNotEqual(tensor_hash(torch.ones(1)), tensor_hash(torch.ones(1, 1)))
        with self.assertRaises(ValueError):
            evidence_hash({"bad": float("nan")})

    def test_shadow_invariance(self):
        spec = importlib.util.spec_from_file_location("filter_fixture", Path(FILTER))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        q = np.random.default_rng(3).normal(size=(8, 12))
        baseline = module.run_hdbscan_filter(q)
        diagnostics = {}
        observed = module.run_hdbscan_filter(q, diagnostics=diagnostics)
        assert_equal(baseline, observed)
        before = copy.deepcopy(diagnostics)
        select_audit_candidates(diagnostics, observed[0])
        self.assertEqual(before, diagnostics)
        np.testing.assert_array_equal(np.median(q[baseline[0]], axis=0),
                                      np.median(q[observed[0]], axis=0))

    def test_submission_capture_stops_at_hook(self):
        q = torch.ones(1, 1, 4, 2, requires_grad=True)
        capture = SubmissionCapture(0, "keep")
        with self.assertRaises(SubmissionReady):
            capture.intervene(q)
        self.assertEqual(capture.calls, 1)
        torch.testing.assert_close(q, capture.submitted)
        self.assertFalse(capture.submitted.requires_grad)


if __name__ == "__main__":
    unittest.main()
