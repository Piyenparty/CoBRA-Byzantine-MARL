"""Min-Max ("agr-agnostic") model-poisoning attack.

Faithful reproduction of:
    Shejwalkar & Houmansadr, "Manipulating the Byzantine: Optimizing Model
    Poisoning Attacks and Defenses for Federated Learning," NDSS 2021.

Reference implementations:
    https://github.com/lishenghui/blades (``blades/adversaries/minmax_adversary.py``)
    https://github.com/vrt1shjwlkr/NDSS21-Model-Poisoning (official)

Algorithm: craft a malicious update ``mean - lambda * std`` (per-dimension mean /
std of the honest updates) whose Euclidean distance to the *farthest* honest
update does not exceed the maximum pairwise distance among the honest updates
themselves. The largest such ``lambda`` is found by binary search. Parameter-free
from the caller's perspective (search range / precision are optional kwargs,
defaulting to the blades constants [0, 5] and 0.01).
Full-knowledge attack.
"""

import numpy as np

from .base import BaselineAttack, euclidean_distance_matrix


class MinMaxAttack(BaselineAttack):
    """Min-Max attack: maximise deviation while staying within the honest spread."""

    knowledge = "full"

    def __init__(self, search_high=5.0, precision=0.01):
        # blades hardcodes the binary-search range [0, 5] and stop threshold 0.01.
        self.search_high = float(search_high)
        self.precision = float(precision)

    def craft(self, updates, num_malicious, prev_global_update=None, w_re=None, **kwargs):
        honest = np.asarray(updates, dtype=np.float64)
        c = int(num_malicious)
        high = float(kwargs.get("min_max_search_high", self.search_high))
        precision = float(kwargs.get("min_max_precision", self.precision))

        mean = honest.mean(axis=0)          # [D]
        std = honest.std(axis=0)            # [D]  (population std, ddof=0)

        # threshold = max pairwise distance among the honest updates.
        threshold = euclidean_distance_matrix(honest).max()

        low = 0.0
        mid = low
        while abs(high - low) > precision:
            mid = (low + high) / 2.0
            mal_update = (mean - mid * std)[None, :]                 # [1, D]
            max_dist_to_honest = euclidean_distance_matrix(mal_update, honest).max()
            if max_dist_to_honest < threshold:
                low = mid       # still inside the honest spread -> push further
            else:
                high = mid      # too far -> pull back

        mal_vec = mean - mid * std          # [D]
        # every malicious node submits the same vector
        return np.tile(mal_vec[None, :], (c, 1))
