"""Median model-poisoning attack.

Faithful reproduction of:
    Fang et al., "Local Model Poisoning Attacks to Byzantine-Robust Federated
    Learning," USENIX Security 2020, Section 3.4.

Per the paper, the Median attack uses the *exact same* crafting method as the
Trimmed-mean attack (Section 3.3). These classes are therefore thin subclasses
that reuse the trimmed-mean logic without duplicating any code.
"""

from .trimmed_mean_attack import TrimmedMeanAttackFull, TrimmedMeanAttackPartial


class MedianAttackFull(TrimmedMeanAttackFull):
    """Full-knowledge median attack == full-knowledge trimmed-mean attack."""
    knowledge = "full"


class MedianAttackPartial(TrimmedMeanAttackPartial):
    """Partial-knowledge median attack == partial-knowledge trimmed-mean attack."""
    knowledge = "partial"
