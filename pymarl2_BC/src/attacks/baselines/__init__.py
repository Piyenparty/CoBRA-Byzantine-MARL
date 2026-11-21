"""Pluggable *baseline* model-poisoning attacks (faithful paper reproductions).

Everything the training loop needs lives in this folder:

    make_baseline_attack(attack_type, **params) -> BaselineAttack   (factory.py)
    apply_baseline_attack(q_tensor, honest_ids, traitor_ids, ...)   (adapter.py)

``nq_learner.py`` only calls ``apply_baseline_attack`` -- one line, exactly like
selecting the "advanced" attack -- and all the attack maths stays here.

Supported ``attack_type`` values:
    krum_full, krum_partial,
    trimmed_mean_full, trimmed_mean_partial,
    median_full, median_partial,
    lie,
    ipm, min_max, sign_flipping, gaussian_noise

None of these modules import or reference CoBRA's Stage-1 / Stage-2 logic --
they are generic reproductions usable against any aggregation rule. See
``base.py`` for the shared interface and the paper citations.
"""

from .base import BaselineAttack
from .krum_attack import KrumAttackFull, KrumAttackPartial
from .trimmed_mean_attack import TrimmedMeanAttackFull, TrimmedMeanAttackPartial
from .median_attack import MedianAttackFull, MedianAttackPartial
from .lie_attack import LIEAttack
from .ipm_attack import IPMAttack
from .minmax_attack import MinMaxAttack
from .signflip_attack import SignFlipAttack
from .gaussian_noise_attack import GaussianNoiseAttack
from .factory import make_baseline_attack
from .adapter import apply_baseline_attack

__all__ = [
    "BaselineAttack",
    "KrumAttackFull", "KrumAttackPartial",
    "TrimmedMeanAttackFull", "TrimmedMeanAttackPartial",
    "MedianAttackFull", "MedianAttackPartial",
    "LIEAttack",
    "IPMAttack", "MinMaxAttack", "SignFlipAttack", "GaussianNoiseAttack",
    "make_baseline_attack",
    "apply_baseline_attack",
]
