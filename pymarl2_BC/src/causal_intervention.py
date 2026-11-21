"""Instrumentation for isolated, one-update QMIX counterfactuals."""

import random
from time import perf_counter

import numpy as np
import torch


def rng_state():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(),
            torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None)


def restore_rng(state):
    python, numpy, cpu, cuda = state
    random.setstate(python)
    np.random.set_state(numpy)
    torch.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state_all(cuda)


class UpdateProbe:
    def __init__(self, target, mode=None, reference_ids=()):
        self.target = target
        self.mode = mode
        self.reference_ids = tuple(reference_ids)
        self.first_update = mode is not None
        self.calls = 0
        self.intervention_seconds = 0.0

    def capture_attack(self, raw, center, lambdas):
        self.raw = raw.detach().cpu().clone()
        self.center = center.detach().cpu().clone()
        self.lambdas = lambdas.detach().cpu().clone()

    def intervene(self, submitted):
        if self.calls:
            raise RuntimeError("The first-update intervention was called twice")
        self.calls += 1
        self.submitted = submitted.detach().cpu().clone()
        if self.mode not in {"replace", "detach_target", "center"}:
            # An identity no-op preserves the original gradient path as well as values.
            return submitted
        start = perf_counter()
        if self.mode in {"detach_target", "center"}:
            replacement = (submitted[:, :, self.target, :].detach()
                           if self.mode == "detach_target" else self.center.to(submitted))
            result = submitted.clone()
            result[:, :, self.target, :] = replacement
            self.intervention_seconds = perf_counter() - start
            return result
        if (not self.reference_ids or self.target in self.reference_ids
                or len(set(self.reference_ids)) != len(self.reference_ids)
                or not all(0 <= i < submitted.shape[2] for i in self.reference_ids)):
            raise ValueError("Expected distinct reference IDs excluding the target")
        values = submitted.detach()[:, :, self.reference_ids, :].sort(dim=2).values
        count = len(self.reference_ids)
        median = values[:, :, count // 2, :]
        if count % 2 == 0:
            median = (values[:, :, count // 2 - 1, :] + median) / 2
        self.replacement = median.cpu().clone()
        result = submitted.clone()
        result[:, :, self.target, :] = median
        self.intervention_seconds = perf_counter() - start
        return result

    def record(self, mixer_input, q_tot, targets, mask, loss, parameters):
        self.mixer_input = mixer_input.detach().cpu().clone()
        self.q_tot = q_tot.detach().cpu().clone()
        self.targets = targets.detach().cpu().clone()
        self.mask = mask.detach().cpu().bool().squeeze(-1)
        self.loss = loss.item()
        self.gradient = torch.cat([
            (p.grad.detach() if p.grad is not None else torch.zeros_like(p)).reshape(-1).cpu()
            for p in parameters
        ])
