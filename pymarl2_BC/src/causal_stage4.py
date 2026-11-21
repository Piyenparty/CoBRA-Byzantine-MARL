"""Offline diagnostics for Stage 4 reference sets and initial state identity."""

import hashlib
import json

import numpy as np
import torch


def reference_diagnostics(submitted, mask, target, malicious, accepted):
    oracle = sorted(set(range(submitted.shape[2])) - set(malicious) - {target})
    accepted = sorted(set(accepted))
    candidate = sorted(set(accepted) - {target})
    rejected = sorted(set(range(submitted.shape[2])) - set(accepted))
    # Match bridge sanitization and the Python sideband's float64 median.
    clean = torch.nan_to_num(submitted, nan=0.0, posinf=999.0, neginf=-999.0)
    values = clean[mask].double().numpy()
    oracle_median = np.median(values[:, oracle, :], axis=1)
    candidate_distance = None
    if candidate:
        candidate_median = np.median(values[:, candidate, :], axis=1)
        candidate_distance = float(np.linalg.norm(oracle_median - candidate_median, axis=-1).mean())
    replaces = target in rejected and bool(accepted)
    original_distance = None
    if replaces:
        original = np.median(values[:, accepted, :], axis=1)
        original_distance = float(np.linalg.norm(original - oracle_median, axis=-1).mean())
    return {
        "oracle_reference_ids": oracle,
        "hdbscan_accepted_ids": accepted,
        "hdbscan_reference_ids": candidate,
        "candidate_malicious_ids": sorted(set(candidate) & set(malicious)),
        "oracle_vs_hdbscan_mean_l2": candidate_distance,
        "original_cobra_decision_if_applied": "Replace" if replaces else "Keep",
        "original_cobra_reference_ids_if_replaced": accepted if replaces else [],
        "original_cobra_vs_oracle_mean_l2_if_replaced": original_distance,
        "would_replace_under_original_rule": replaces,
        "formal_replacement_executed": False,
        "valid_steps": int(mask.sum()),
    }


def fingerprint(value):
    digest = hashlib.sha256()

    def add(item):
        if isinstance(item, torch.Tensor):
            digest.update(b"torch")
            add(item.detach().cpu().contiguous().numpy())
        elif isinstance(item, np.ndarray):
            add((item.dtype.str, item.shape))
            digest.update(item.nbytes.to_bytes(8, "little"))
            digest.update(item.tobytes())
        elif isinstance(item, dict):
            digest.update(b"{")
            for key in sorted(item, key=repr):
                add(key)
                add(item[key])
            digest.update(b"}")
        elif isinstance(item, (tuple, list)):
            digest.update(b"[")
            for element in item:
                add(element)
            digest.update(b"]")
        else:
            encoded = json.dumps(item, allow_nan=False).encode()
            digest.update(len(encoded).to_bytes(8, "little"))
            digest.update(encoded)

    add(value)
    return digest.hexdigest()
