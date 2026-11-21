import unittest

import torch

from causal_stage4 import fingerprint, reference_diagnostics


class Stage4DiagnosticsTest(unittest.TestCase):
    def test_leave_one_out_uses_accepted_even_when_contaminated(self):
        q = torch.tensor([[[[1.], [100.], [3.], [4.], [7.]]]])
        result = reference_diagnostics(q, torch.ones(1, 1, dtype=torch.bool), 3, [1], [0, 1, 2, 3, 4])
        self.assertEqual(result["oracle_reference_ids"], [0, 2, 4])
        self.assertEqual(result["hdbscan_reference_ids"], [0, 1, 2, 4])
        self.assertEqual(result["candidate_malicious_ids"], [1])
        self.assertEqual(result["oracle_vs_hdbscan_mean_l2"], 2)
        self.assertEqual(result["original_cobra_decision_if_applied"], "Keep")

    def test_original_reference_only_applies_to_rejected_targets(self):
        q = torch.arange(5.).reshape(1, 1, 5, 1)
        result = reference_diagnostics(q, torch.ones(1, 1, dtype=torch.bool), 3, [1], [0, 1, 2, 4])
        self.assertEqual(result["original_cobra_reference_ids_if_replaced"], [0, 1, 2, 4])
        self.assertTrue(result["would_replace_under_original_rule"])
        self.assertFalse(result["formal_replacement_executed"])

    def test_fingerprint_is_order_independent_for_mappings_and_tracks_values(self):
        x = torch.tensor([1., 2.])
        self.assertEqual(fingerprint({"a": x, "b": 2}), fingerprint({"b": 2, "a": x.clone()}))
        self.assertNotEqual(fingerprint(x), fingerprint(x + 1))


if __name__ == "__main__":
    unittest.main()
