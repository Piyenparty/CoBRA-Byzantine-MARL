"""Shared interface / utilities for the pluggable *baseline* model-poisoning attacks.

These modules are faithful, self-contained reproductions of published attacks:

    Fang et al., "Local Model Poisoning Attacks to Byzantine-Robust Federated
    Learning," USENIX Security 2020.
    Baruch et al., "A Little Is Enough: Circumventing Defenses For Distributed
    Learning," NeurIPS 2019.

IMPORTANT (fidelity constraint):
    Nothing in this folder may import or reason about CoBRA's Stage-1 / Stage-2
    logic. The whole point of these baselines is to test CoBRA against attacks
    that were *not* designed with knowledge of CoBRA's internals. Keep every
    module here generic (usable against any aggregation rule) so its fidelity to
    the original papers stays easy to audit.

All attacks operate on plain NumPy float64 arrays of shape ``[N, D]`` where each
row is one node's flattened update vector (the analogue of the "local model" /
"gradient" ``w_i`` in the papers). The caller (``nq_learner.py``) is responsible
for flattening the per-agent Q-value tensor into rows and reshaping the crafted
rows back afterwards.
"""

import numpy as np


def euclidean_distance_matrix(a, b=None):
    """Pairwise Euclidean distances.

    Generic utility only (no attack-specific or CoBRA-specific behaviour).

    a: [n, D]; b: [m, D] (defaults to ``a``). Returns [n, m] distances.
    """
    a = np.asarray(a, dtype=np.float64)
    if b is None:
        b = a
    else:
        b = np.asarray(b, dtype=np.float64)
    # ||x - y||^2 = ||x||^2 + ||y||^2 - 2 x.y  (clip tiny negatives from round-off)
    aa = np.sum(a * a, axis=1)[:, None]
    bb = np.sum(b * b, axis=1)[None, :]
    d2 = aa + bb - 2.0 * a @ b.T
    return np.sqrt(np.maximum(d2, 0.0))


def direction_vector(w_re, prev_global=None):
    """Per-dimension "would-have-been" direction ``s`` (Fang 2020).

    ``s_j = +1`` if global parameter ``j`` increased this round relative to the
    previous round (without attack), else ``-1``. Zeros are mapped to ``+1`` so
    ``s`` never vanishes.

    If ``prev_global`` is unavailable (e.g. the very first round), fall back to
    ``sign(w_re)`` -- this matches the "sgn" direction the surrounding codebase
    already uses as a sensible default.
    """
    w_re = np.asarray(w_re, dtype=np.float64)
    if prev_global is None:
        s = np.sign(w_re)
    else:
        s = np.sign(w_re - np.asarray(prev_global, dtype=np.float64))
    s[s == 0.0] = 1.0
    return s


class BaselineAttack:
    """Common interface for every baseline attack.

    Subclasses set ``knowledge`` to ``"full"`` or ``"partial"``. The caller uses
    this flag to decide which set of rows to hand in as ``updates``:

    * full knowledge    -> this round's honest (currently-benign) updates.
    * partial knowledge -> only the attacker-controlled nodes' own
                           before-attack updates.
    """

    knowledge = "full"

    def craft(self, updates, num_malicious, prev_global_update=None, w_re=None, **kwargs):
        """Craft the malicious updates.

        updates: array of shape ``[N, D]`` -- honest updates (full knowledge) or
            the compromised nodes' own before-attack updates (partial knowledge).
        num_malicious: int, number of compromised nodes this round (``c``).
        prev_global_update: previous round's aggregated global vector (``[D]``),
            used to estimate the per-dimension direction ``s``. May be ``None``.
        w_re: the global update received at the start of this round (``[D]``).
            When ``None`` it is estimated as ``mean(updates, axis=0)``.
        Returns: array of shape ``[num_malicious, D]``.
        """
        raise NotImplementedError
