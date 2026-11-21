"""Factory: instantiate a baseline attack by name.

Kept separate from ``__init__`` so ``adapter.py`` can import it without a
circular import.
"""

from .krum_attack import KrumAttackFull, KrumAttackPartial
from .trimmed_mean_attack import TrimmedMeanAttackFull, TrimmedMeanAttackPartial
from .median_attack import MedianAttackFull, MedianAttackPartial
from .lie_attack import LIEAttack
from .ipm_attack import IPMAttack
from .minmax_attack import MinMaxAttack
from .signflip_attack import SignFlipAttack
from .gaussian_noise_attack import GaussianNoiseAttack


def make_baseline_attack(attack_type, epsilon=0.01, b=2.0, z=1.5,
                         ipm_scale=1.0, gaussian_mean=0.0, gaussian_std=None,
                         **kwargs):
    """Instantiate a baseline attack by name.

    epsilon       -> Krum (radius for extra crafted duplicates).
    b             -> Trimmed-mean / Median (magnitude multiplier).
    z             -> LIE (number of standard deviations).
    ipm_scale     -> IPM (negative-mean scaling factor).
    gaussian_mean -> Gaussian Noise (noise mean).
    gaussian_std  -> Gaussian Noise (noise std; None -> calibrate from honest std).
    Extra kwargs are ignored so callers can pass a shared config blindly.
    """
    at = attack_type.lower()
    if at == "krum_full":
        return KrumAttackFull(epsilon=epsilon)
    if at == "krum_partial":
        return KrumAttackPartial(epsilon=epsilon)
    if at == "trimmed_mean_full":
        return TrimmedMeanAttackFull(b=b)
    if at == "trimmed_mean_partial":
        return TrimmedMeanAttackPartial(b=b)
    if at == "median_full":
        return MedianAttackFull(b=b)
    if at == "median_partial":
        return MedianAttackPartial(b=b)
    if at == "lie":
        return LIEAttack(z=z)
    if at == "ipm":
        return IPMAttack(scale=ipm_scale)
    if at == "min_max":
        return MinMaxAttack()
    if at == "sign_flipping":
        return SignFlipAttack()
    if at == "gaussian_noise":
        return GaussianNoiseAttack(mean=gaussian_mean, std=gaussian_std)
    raise ValueError(f"Unknown baseline attack_type: {attack_type!r}")
