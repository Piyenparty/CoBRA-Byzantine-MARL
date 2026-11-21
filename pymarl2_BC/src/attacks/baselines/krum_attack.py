"""Krum model-poisoning attack.

Faithful reproduction of:
    Fang et al., "Local Model Poisoning Attacks to Byzantine-Robust Federated
    Learning," USENIX Security 2020, Section 3.2.

Both the full-knowledge (``KrumAttackFull``) and partial-knowledge
(``KrumAttackPartial``) variants are implemented. The ``_krum_select`` routine
is the attacker's *own* Krum oracle used only to drive the binary search on the
scaling factor ``lambda`` -- it is NOT the real defense and does not know
anything about CoBRA.
"""

import numpy as np

from .base import BaselineAttack, direction_vector, euclidean_distance_matrix


def _krum_select(candidates, num_malicious):
    """Standard Krum rule (attacker oracle).

    For each candidate, sum the Euclidean distances to its ``n - c - 2`` closest
    neighbours; return the index of the candidate with the smallest sum.

    ``candidates``: [n, D]. ``num_malicious``: assumed Byzantine count ``c``.
    """
    candidates = np.asarray(candidates, dtype=np.float64)
    n = candidates.shape[0]
    if n == 1:
        return 0
    dists = euclidean_distance_matrix(candidates)
    # number of closest neighbours to sum over (exclude self); guard tiny n
    k = max(1, min(n - num_malicious - 2, n - 1))
    scores = np.empty(n, dtype=np.float64)
    for i in range(n):
        row = np.sort(dists[i])  # dists[i, i] == 0 sorts first
        scores[i] = np.sum(row[1:k + 1])  # skip self, take k closest
    return int(np.argmin(scores))


class _KrumAttackBase(BaselineAttack):
    def __init__(self, epsilon=0.01, lambda_init=None, min_lambda=1e-5, max_iter=None):
        # epsilon: radius for sampling the extra crafted duplicates (Section 3.2 step 5).
        self.epsilon = float(epsilon)
        self.lambda_init = lambda_init          # None -> use theoretical upper bound
        self.min_lambda = float(min_lambda)
        self.max_iter = max_iter                # None -> derived from lambda range

    # -- helpers ---------------------------------------------------------------
    def _lambda_upper_bound(self, benign, w_re, num_malicious):
        """Theorem 1 upper bound on ``lambda`` computed over ``benign`` set."""
        benign = np.asarray(benign, dtype=np.float64)
        m = benign.shape[0]          # size of the visible benign set
        d = benign.shape[1]
        c = num_malicious
        sqrt_d = np.sqrt(d)

        # term 1: min over benign i of sum of distances to its closest (m-c-2) benign
        dists = euclidean_distance_matrix(benign)
        k = max(1, min(m - c - 2, m - 1))
        per_i = np.empty(m, dtype=np.float64)
        for i in range(m):
            row = np.sort(dists[i])
            per_i[i] = np.sum(row[1:k + 1])
        denom = (m - 2 * c - 1)
        if denom <= 0:
            denom = 1  # guard degenerate small-cluster case
        term1 = per_i.min() / (denom * sqrt_d)

        # term 2: max over benign i of D(w_i, w_Re)
        d_to_re = np.linalg.norm(benign - w_re[None, :], axis=1)
        term2 = d_to_re.max() / sqrt_d
        return float(term1 + term2)

    def _sample_within_epsilon(self, center, count, rng):
        """Random vectors within Euclidean distance ``epsilon`` of ``center``."""
        d = center.shape[0]
        out = np.empty((count, d), dtype=np.float64)
        for i in range(count):
            direction = rng.standard_normal(d)
            norm = np.linalg.norm(direction) + 1e-12
            radius = self.epsilon * rng.random()  # uniform in [0, epsilon)
            out[i] = center + direction / norm * radius
        return out


class KrumAttackFull(_KrumAttackBase):
    """Full-knowledge Krum attack (attacker sees all nodes' updates)."""

    knowledge = "full"

    def craft(self, updates, num_malicious, prev_global_update=None, w_re=None, **kwargs):
        honest = np.asarray(updates, dtype=np.float64)
        c = int(num_malicious)
        d = honest.shape[1]
        rng = np.random.default_rng(kwargs.get("seed", None))
        if w_re is None:
            w_re = honest.mean(axis=0)
        w_re = np.asarray(w_re, dtype=np.float64)

        s = direction_vector(w_re, prev_global_update)

        # Total node count m = honest + malicious (Theorem 1 uses the full set).
        lam = self.lambda_init
        if lam is None:
            lam = self._lambda_upper_bound(honest, w_re, c)

        # Binary search: start at the upper bound, halve until w'_1 is selected.
        chosen_lambda = 0.0
        while lam >= self.min_lambda:
            w1 = w_re - lam * s
            # candidate set = c copies of w'_1 + honest updates
            crafted_block = np.tile(w1[None, :], (c, 1))
            candidates = np.vstack([crafted_block, honest])
            picked = _krum_select(candidates, c)
            if picked < c:  # a crafted update won -> success
                chosen_lambda = lam
                break
            lam *= 0.5

        w1 = w_re - chosen_lambda * s
        result = np.empty((c, d), dtype=np.float64)
        result[0] = w1
        if c > 1:
            # remaining c-1 crafted updates: random vectors within epsilon of w'_1
            result[1:] = self._sample_within_epsilon(w1, c - 1, rng)
        return result


class KrumAttackPartial(_KrumAttackBase):
    """Partial-knowledge Krum attack (attacker sees only its own nodes)."""

    knowledge = "partial"

    def craft(self, updates, num_malicious, prev_global_update=None, w_re=None, **kwargs):
        own = np.asarray(updates, dtype=np.float64)  # compromised nodes' own updates
        c = int(num_malicious)
        d = own.shape[1]
        rng = np.random.default_rng(kwargs.get("seed", None))
        if w_re is None:
            w_re = own.mean(axis=0)
        w_re = np.asarray(w_re, dtype=np.float64)

        # Estimate direction from the compromised nodes' own mean vs w_Re.
        w_tilde = own.mean(axis=0)
        s_hat = np.sign(w_tilde - w_re)
        s_hat[s_hat == 0.0] = 1.0

        lam_start = self.lambda_init
        if lam_start is None:
            lam_start = self._lambda_upper_bound(own, w_re, c)

        # Try with 1 crafted candidate; if unsolved, add duplicate crafted copies
        # (up to all c slots) and retry -- Section 3.2 partial-knowledge step 4.
        chosen_lambda = None
        n_crafted = 1
        while chosen_lambda is None and n_crafted <= c:
            lam = lam_start
            while lam >= self.min_lambda:
                w1 = w_re - lam * s_hat
                crafted_block = np.tile(w1[None, :], (n_crafted, 1))
                candidates = np.vstack([crafted_block, own])
                picked = _krum_select(candidates, c)
                if picked < n_crafted:  # a crafted update won
                    chosen_lambda = lam
                    break
                lam *= 0.5
            if chosen_lambda is None:
                n_crafted += 1

        if chosen_lambda is None:
            chosen_lambda = 0.0

        w1 = w_re - chosen_lambda * s_hat
        result = np.empty((c, d), dtype=np.float64)
        result[0] = w1
        if c > 1:
            result[1:] = self._sample_within_epsilon(w1, c - 1, rng)
        return result
