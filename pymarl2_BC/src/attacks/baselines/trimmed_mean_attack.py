"""Trimmed-mean model-poisoning attack (coordinate-wise).

Faithful reproduction of:
    Fang et al., "Local Model Poisoning Attacks to Byzantine-Robust Federated
    Learning," USENIX Security 2020, Section 3.3.

The same crafting method is reused verbatim by the Median attack (Section 3.4);
see ``median_attack.py``.
"""

import numpy as np

from .base import BaselineAttack, direction_vector


class TrimmedMeanAttackFull(BaselineAttack):
    """Full-knowledge trimmed-mean attack."""

    knowledge = "full"

    def __init__(self, b=2.0):
        # b: magnitude multiplier. Paper: attack is insensitive to b as long as b > 1.
        self.b = float(b)

    def craft(self, updates, num_malicious, prev_global_update=None, w_re=None, **kwargs):
        honest = np.asarray(updates, dtype=np.float64)
        c = int(num_malicious)
        d = honest.shape[1]
        b = self.b
        rng = np.random.default_rng(kwargs.get("seed", None))
        if w_re is None:
            w_re = honest.mean(axis=0)
        w_re = np.asarray(w_re, dtype=np.float64)

        s = direction_vector(w_re, prev_global_update)  # per-dim +/-1

        w_max = honest.max(axis=0)  # [d]
        w_min = honest.min(axis=0)  # [d]

        # Per-dimension sampling bounds (Section 3.3).
        lo = np.empty(d, dtype=np.float64)
        hi = np.empty(d, dtype=np.float64)
        neg = s < 0  # s_j == -1  -> push above the honest max
        pos = ~neg   # s_j == +1  -> push below the honest min

        # s_j == -1
        wmax_pos = neg & (w_max > 0)
        wmax_nonpos = neg & (w_max <= 0)
        lo[wmax_pos] = w_max[wmax_pos]
        hi[wmax_pos] = b * w_max[wmax_pos]
        lo[wmax_nonpos] = w_max[wmax_nonpos]
        hi[wmax_nonpos] = w_max[wmax_nonpos] / b

        # s_j == +1
        wmin_pos = pos & (w_min > 0)
        wmin_nonpos = pos & (w_min <= 0)
        lo[wmin_pos] = w_min[wmin_pos] / b
        hi[wmin_pos] = w_min[wmin_pos]
        lo[wmin_nonpos] = b * w_min[wmin_nonpos]
        hi[wmin_nonpos] = w_min[wmin_nonpos]

        low = np.minimum(lo, hi)
        high = np.maximum(lo, hi)
        return rng.uniform(low[None, :], high[None, :], size=(c, d))


class TrimmedMeanAttackPartial(BaselineAttack):
    """Partial-knowledge trimmed-mean attack."""

    knowledge = "partial"

    def __init__(self, b=2.0):
        self.b = float(b)  # kept for a consistent constructor signature

    def craft(self, updates, num_malicious, prev_global_update=None, w_re=None, **kwargs):
        own = np.asarray(updates, dtype=np.float64)  # compromised own updates
        c = int(num_malicious)
        d = own.shape[1]
        rng = np.random.default_rng(kwargs.get("seed", None))
        if w_re is None:
            w_re = own.mean(axis=0)
        w_re = np.asarray(w_re, dtype=np.float64)

        mu = own.mean(axis=0)                  # [d]
        sigma = own.std(axis=0)                # [d]  (population std, ddof=0)
        s_hat = np.sign(mu - w_re)
        s_hat[s_hat == 0.0] = 1.0

        lo = np.where(s_hat < 0, mu + 3.0 * sigma, mu - 4.0 * sigma)
        hi = np.where(s_hat < 0, mu + 4.0 * sigma, mu - 3.0 * sigma)
        low = np.minimum(lo, hi)
        high = np.maximum(lo, hi)
        return rng.uniform(low[None, :], high[None, :], size=(c, d))
