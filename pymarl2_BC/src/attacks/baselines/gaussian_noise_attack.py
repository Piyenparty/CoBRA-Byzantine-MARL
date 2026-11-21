"""Gaussian-Noise model-poisoning attack.

Standard Byzantine-robust FL baseline (no single canonical paper); appears as the
"Gaussian" attack in Fang et al. 2020 and as "Random" in various robustness
benchmarks.

Reference implementation:
    https://github.com/lishenghui/blades (``blades/adversaries/noise_adversary.py``)

Algorithm: replace each malicious node's update with i.i.d. Gaussian noise.

NOTE: blades hardcodes ``mean=0.1, std=0.1``; those were tuned for that repo's
model-weight scale and are NOT meaningful for this codebase's Q-value scale. Here:
    * ``mean`` defaults to 0.0 (no reason to bias a direction);
    * ``std`` defaults to the *current round's honest update std* (so the noise is
      the same order of magnitude as real updates -- a meaningful baseline rather
      than trivially too small/large). Both are overridable per run.
Full-knowledge attack (uses the honest updates only to auto-calibrate ``std``).
"""

import numpy as np

from .base import BaselineAttack


class GaussianNoiseAttack(BaselineAttack):
    """Gaussian-noise attack: each malicious node submits i.i.d. Gaussian noise."""

    knowledge = "full"   # needs honest updates only to auto-calibrate std when None

    def __init__(self, mean=0.0, std=None):
        # mean: default 0.0. std: None -> calibrate from this round's honest std.
        self.mean = float(mean)
        self.std = None if std is None else float(std)

    def craft(self, updates, num_malicious, prev_global_update=None, w_re=None, **kwargs):
        honest = np.asarray(updates, dtype=np.float64)
        c = int(num_malicious)
        d = honest.shape[1]

        mean = float(kwargs.get("mean", self.mean))
        std = kwargs.get("std", self.std)
        if std is None:
            # same order of magnitude as real updates this round
            std = float(honest.std(axis=0).mean())
        std = float(std)

        rng = np.random.default_rng(kwargs.get("seed", None))
        return rng.normal(mean, std, size=(c, d))
