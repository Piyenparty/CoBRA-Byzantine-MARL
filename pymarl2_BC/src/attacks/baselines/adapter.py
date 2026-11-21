"""PyMARL <-> baseline-attack glue.

This is the *only* place that knows about torch tensors and the per-agent
Q-value layout used by ``nq_learner.py``. The actual attack maths lives in the
pure-NumPy modules (``krum_attack.py``, ``trimmed_mean_attack.py``,
``median_attack.py``, ``lie_attack.py``) and stays faithful to the papers.

Keeping the glue here means ``nq_learner.py`` only ever *calls* an attack from
this folder -- exactly like it selects the "advanced" attack, just one line.

Nothing here references CoBRA's Stage-1 / Stage-2 logic.
"""

import csv
import os

import numpy as np
import torch as th

from .factory import make_baseline_attack


def apply_baseline_attack(q_tensor, honest_ids, traitor_ids, attack_type,
                          prev_global_q=None, epsilon=0.01, b=2.0, z=1.5,
                          ipm_scale=1.0, gaussian_mean=0.0, gaussian_std=None,
                          step=0, log_csv="attack_magnitude_log.csv"):
    """Overwrite the malicious agents' Q-values in-place with a baseline attack.

    q_tensor: torch tensor ``[B, S, N, A]`` -- this round's per-agent Q-values.
        Modified in place: the ``traitor_ids`` slots are replaced by crafted
        (detached) values, so no gradient flows through the poison.
    honest_ids / traitor_ids: agent-index lists (currently-honest vs malicious).
    attack_type: one of the names accepted by ``make_baseline_attack``.
    prev_global_q: previous round's global vector (1D numpy) or ``None``.
    epsilon / b / z: per-attack hyperparameters (Krum / Trimmed-Mean+Median / LIE).
    ipm_scale: IPM negative-mean scaling factor.
    gaussian_mean / gaussian_std: Gaussian-noise mean / std (std None -> calibrate
        from this round's honest update std).
    step: value logged for eyeballing attack magnitude over time.

    Returns the new ``prev_global_q`` (this round's honest mean, 1D numpy) so the
    caller can cache it for the next round's direction estimate.
    """
    attacker = make_baseline_attack(attack_type, epsilon=epsilon, b=b, z=z,
                                    ipm_scale=ipm_scale, gaussian_mean=gaussian_mean,
                                    gaussian_std=gaussian_std)

    B, S, N, A = q_tensor.shape
    c = len(traitor_ids)

    # Each node = one model: flatten its [B, S, A] block into one D=B*S*A vector.
    # (Matches how the defense treats each agent as a single long vector.)
    honest_slice = q_tensor[:, :, honest_ids, :].detach().cpu().double().numpy()   # [B,S,H,A]
    honest_arr = np.moveaxis(honest_slice, 2, 0).reshape(len(honest_ids), -1)      # [H, D]
    own_slice = q_tensor[:, :, traitor_ids, :].detach().cpu().double().numpy()     # [B,S,c,A]
    own_arr = np.moveaxis(own_slice, 2, 0).reshape(c, -1)                          # [c, D]

    # w_Re: the "received global" this round ~= mean of honest flattened vectors.
    w_re = honest_arr.mean(axis=0)                                                 # [D]

    # full knowledge sees all honest updates; partial sees only its own c nodes.
    updates_in = honest_arr if attacker.knowledge == "full" else own_arr
    crafted = attacker.craft(updates_in, c, prev_global_update=prev_global_q,
                             w_re=w_re)                                            # [c, D]

    # Write the crafted rows back into the malicious agents' slots (detached).
    for idx, t_id in enumerate(traitor_ids):
        poisoned = crafted[idx].reshape(B, S, A)
        q_tensor[:, :, t_id, :] = th.as_tensor(
            poisoned, dtype=q_tensor.dtype, device=q_tensor.device)

    # Magnitude log (crafted vs honest centre) for a quick sanity eyeball.
    actual_norm = float(np.linalg.norm(crafted - w_re[None, :], axis=1).mean())
    file_exists = os.path.isfile(log_csv)
    with open(log_csv, mode="a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Step", "Attack_Type", "Lambda_Opt_Mean", "Actual_Norm"])
        writer.writerow([step, attack_type, 0.0, actual_norm])

    return w_re
