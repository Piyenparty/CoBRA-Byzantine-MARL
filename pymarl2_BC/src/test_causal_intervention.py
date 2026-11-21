import unittest

import torch

from causal_diagnostics import decision_metrics, paired_returns
from causal_intervention import UpdateProbe


class InterventionTest(unittest.TestCase):
    def test_replace_even_median_without_reference_gradient(self):
        submitted = torch.tensor([[[[9., 8.], [0., 4.], [2., 0.]]]], requires_grad=True)
        probe = UpdateProbe(0, "replace", [1, 2])
        result = probe.intervene(submitted)
        torch.testing.assert_close(result[:, :, 0, :], torch.tensor([[[1., 2.]]]))
        torch.testing.assert_close(result[:, :, 1:, :], submitted[:, :, 1:, :])
        result[:, :, 0, :].sum().backward(retain_graph=True)
        torch.testing.assert_close(submitted.grad, torch.zeros_like(submitted))
        submitted.grad.zero_()
        result.sum().backward()
        expected = torch.ones_like(submitted)
        expected[:, :, 0, :] = 0
        torch.testing.assert_close(submitted.grad, expected)
        with self.assertRaises(RuntimeError):
            probe.intervene(submitted)

    def test_noop_preserves_gradient_path(self):
        submitted = torch.ones(1, 1, 3, 2, requires_grad=True)
        result = UpdateProbe(0, "noop").intervene(submitted)
        result.sum().backward()
        torch.testing.assert_close(submitted.grad, torch.ones_like(submitted))

    def test_target_cannot_be_a_reference(self):
        with self.assertRaises(ValueError):
            UpdateProbe(0, "replace", [0, 1]).intervene(torch.zeros(1, 1, 3, 2))

    def test_action_diagnostics_exclude_padding_and_unavailable_actions(self):
        keep = torch.tensor([[[[3., 2., 100.]], [[3., 2., 1.]], [[9., 0., 0.]]]])
        replace = torch.tensor([[[[1., 2., -100.]], [[3., 2., 1.]], [[0., 9., 0.]]]])
        available = torch.tensor([[[[1, 1, 0]], [[1, 1, 1]], [[1, 1, 1]]]])
        valid = torch.tensor([[[1], [1], [0]]])
        record = decision_metrics(keep, replace, available, valid, target=0)
        self.assertEqual(record["valid_action_count"], 2)
        self.assertEqual(record["action_disagreement_rate"], 0.5)
        self.assertEqual(record["chosen_action_q_gap"], 1.0)
        self.assertEqual(record["max_available_q_difference"], 2.0)

    def test_return_diagnostics_preserve_pairing_and_handle_single_episode(self):
        record = paired_returns([0., 10., 5.], [5., 10., 0.], [10, 11, 12])
        self.assertEqual(record["paired_episode_return_differences"], [-5., 0., 5.])
        self.assertEqual(record["mean_delta_return"], 0)
        self.assertEqual(record["std_delta_return"], 5)
        low, high = record["paired_t_interval_95"]
        self.assertLess(low, 0)
        self.assertGreater(high, 0)
        self.assertIsNone(paired_returns([0.], [5.], [10])["paired_t_interval_95"])


if __name__ == "__main__":
    unittest.main()
