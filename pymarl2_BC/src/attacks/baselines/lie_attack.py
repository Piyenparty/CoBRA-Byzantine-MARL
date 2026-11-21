"""LIE ("A Little Is Enough") model-poisoning attack.

Faithful reproduction of:
    Baruch et al., "A Little Is Enough: Circumventing Defenses For Distributed
    Learning," NeurIPS 2019.

Reference implementation:
    https://github.com/moranant/attacking_distributed_learning (``malicious.py``)
"""

import numpy as np

from .base import BaselineAttack


class LIEAttack(BaselineAttack):
    """LIE attack: every malicious node submits ``mean - z * std`` of honest updates."""

    knowledge = "full"

    def __init__(self, z=1.5):
        # z (a.k.a. num_std): the reference repo's default is 1.5.
        # NOTE: this is *not* the theoretically optimal z_max derived in the
        # original paper (which solves a bound involving the standard normal CDF,
        # the number of workers n and the number of compromised workers m). The
        # public reference implementation simply exposes z as a tunable
        # hyperparameter, and we do the same for consistency with that codebase.
        self.z = float(z)

    def craft(self, updates, num_malicious, prev_global_update=None, w_re=None, **kwargs):
        honest = np.asarray(updates, dtype=np.float64)
        c = int(num_malicious)
        z = float(kwargs.get("z", self.z))

        mean = honest.mean(axis=0)
        std = honest.std(axis=0)             # population std (ddof=0)
        mal_update = mean - z * std          # [d]
        # every malicious node submits the same vector
        return np.tile(mal_update[None, :], (c, 1))
