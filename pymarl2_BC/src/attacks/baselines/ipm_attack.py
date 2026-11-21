"""IPM (Inner Product Manipulation) model-poisoning attack.

Faithful reproduction of:
    Xie, Koyejo, Gupta, "Fall of Empires: Breaking Byzantine-tolerant SGD by
    Inner Product Manipulation," UAI 2019/2020.

Reference implementation:
    https://github.com/lishenghui/blades (``blades/adversaries/ipm_adversary.py``)

Algorithm: every malicious node submits the negative honest mean, scaled by a
factor ``ipm_scale`` -- this drives the inner product between the aggregated
update and the true gradient negative, breaking Byzantine-tolerant aggregation.
Full-knowledge attack (needs the honest updates directly).
"""

import numpy as np

from .base import BaselineAttack


class IPMAttack(BaselineAttack):
    """IPM attack: every malicious node submits ``-scale * mean(honest)``."""

    knowledge = "full"

    def __init__(self, scale=0.1):
        # scale (ipm_scale): blades default is 1.0.
        self.scale = float(scale)

    def craft(self, updates, num_malicious, prev_global_update=None, w_re=None, **kwargs):
        honest = np.asarray(updates, dtype=np.float64)
        c = int(num_malicious)
        scale = float(kwargs.get("scale", self.scale))

        mean = honest.mean(axis=0)          # [D]
        mal_update = -scale * mean          # [D]
        # every malicious node submits the same vector
        return np.tile(mal_update[None, :], (c, 1))
