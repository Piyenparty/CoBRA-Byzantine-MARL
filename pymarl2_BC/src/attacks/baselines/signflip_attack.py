"""Sign-Flipping model-poisoning attack.

Standard Byzantine-robust FL baseline (no single canonical paper); used e.g. in
Blanchard et al. 2017 and Fang et al. 2020.

Reference implementation:
    https://github.com/lishenghui/blades (``blades/adversaries/signflip_adversary.py``)

Algorithm: each malicious node negates its *own* would-be honest update. Unlike
IPM / Min-Max / Krum / Trimmed-Mean, it needs no access to other nodes' updates
-- hence a partial-knowledge attack that operates purely on the compromised
nodes' own before-attack updates.
"""

import numpy as np

from .base import BaselineAttack


class SignFlipAttack(BaselineAttack):
    """Sign-flipping attack: each malicious node submits ``-own_update``."""

    knowledge = "partial"   # operates on the compromised nodes' own updates only

    def craft(self, updates, num_malicious, prev_global_update=None, w_re=None, **kwargs):
        own = np.asarray(updates, dtype=np.float64)   # [c, D] -- each malicious node's own
        # exact elementwise negation of every malicious node's own update
        return -own
