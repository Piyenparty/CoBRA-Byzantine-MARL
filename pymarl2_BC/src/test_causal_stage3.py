import unittest

import torch

from causal_intervention import UpdateProbe


class ContrastGradientTest(unittest.TestCase):
    def test_detach_preserves_other_agent_gradients(self):
        raw = torch.arange(6., requires_grad=True)
        submitted = raw.reshape(1, 1, 3, 2)
        result = UpdateProbe(1, "detach_target").intervene(submitted)
        torch.testing.assert_close(result, submitted)
        result.sum().backward()
        torch.testing.assert_close(raw.grad, torch.tensor([1., 1., 0., 0., 1., 1.]))
        torch.testing.assert_close(submitted.flatten(), torch.arange(6.))

    def test_center_has_no_reference_or_target_gradient(self):
        raw = torch.arange(6., requires_grad=True)
        submitted = raw.reshape(1, 1, 3, 2)
        probe = UpdateProbe(1, "center")
        center = submitted[:, :, [0, 2], :].mean(dim=2)
        probe.capture_attack(submitted[:, :, 1, :], center, torch.zeros(1, 1, 1, 1))
        result = probe.intervene(submitted)
        torch.testing.assert_close(result, submitted)
        result.sum().backward()
        torch.testing.assert_close(raw.grad, torch.tensor([1., 1., 0., 0., 1., 1.]))


if __name__ == "__main__":
    unittest.main()
