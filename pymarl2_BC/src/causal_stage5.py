"""Observable-only candidate selection and a local evidence encoding."""

import hashlib
import json

import torch


T1 = "singleton_noise_safe_anchor"
T2 = "cluster_size_auto_pass"
T3 = "deviant_noncompact_pass"
PRIORITY = (T1, T3, T2)


def select_audit_candidates(diagnostics, accepted_ids, triggered_budget=1, control_budget=1):
    accepted = set(accepted_ids)
    reasons = {i: [] for i in range(len(diagnostics["labels"]))}
    cluster_events = []
    noise = diagnostics["noise_agent_ids"]
    if len(noise) == 1 and set(noise) == set(diagnostics["safe_reference_ids"]):
        if noise[0] in accepted:
            reasons[noise[0]].append(T1)
    threshold = diagnostics["cluster_size_threshold"]
    for cluster in diagnostics["clusters"]:
        reason = None
        if cluster["size"] > threshold and cluster["reason"] == "size_above_threshold":
            reason = T2
        elif (cluster["size"] <= threshold
              and cluster["deviation_score"] > diagnostics["deviation_threshold"]
              and cluster["compactness_score"] >= diagnostics["compactness_threshold"]):
            reason = T3
        members = sorted(accepted.intersection(cluster["agent_ids"]))
        if reason and members:
            cluster_events.append({"label": cluster["label"], "reason": reason, "agent_ids": members})
            for member in members:
                reasons[member].append(reason)
    reasons = {i: sorted(items, key=PRIORITY.index) for i, items in reasons.items()}
    candidates = sorted((i for i, items in reasons.items() if items),
                        key=lambda i: (PRIORITY.index(reasons[i][0]), i))
    controls = sorted(i for i in reasons if not reasons[i])
    return {"reasons": reasons, "candidates": candidates, "selected_triggered": candidates[:triggered_budget],
            "selected_controls": controls[:control_budget], "triggered_clusters": cluster_events,
            "control_status": "available" if controls else "no_untriggered_control_available"}


def reference_median(submission, accepted_ids, target):
    references = sorted(set(accepted_ids) - {target})
    if (not references or submission.ndim != 4
            or not 0 <= target < submission.shape[2]
            or any(i < 0 or i >= submission.shape[2] for i in references)):
        return references, None
    vectors = submission[:, :, references, :]
    if not torch.isfinite(vectors).all() or not torch.isfinite(submission[:, :, target, :]).all():
        return references, None
    sorted_q = vectors.sort(dim=2).values
    count = len(references)
    median = sorted_q[:, :, count // 2, :]
    if count % 2 == 0:
        median = (sorted_q[:, :, count // 2 - 1, :] + median) / 2
    return references, median if torch.isfinite(median).all() else None


def evaluate_candidates(candidates, ground_truth, population):
    candidates, ground_truth, population = set(candidates), set(ground_truth), set(population)
    malicious = len(candidates & ground_truth)
    benign = len(candidates - ground_truth)
    return {"triggered_malicious": malicious, "triggered_benign": benign,
            "malicious": len(ground_truth), "benign": len(population - ground_truth)}


def canonical_json(payload):
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def evidence_hash(payload):
    return hashlib.sha256(canonical_json(payload)).hexdigest()


def tensor_hash(tensor):
    array = tensor.detach().cpu().contiguous().numpy()
    array = array.astype(array.dtype.newbyteorder("<"), copy=False)
    header = {"shape": list(array.shape), "dtype": array.dtype.str, "device": "cpu",
              "order": "C", "schema": "stage5-tensor-v1"}
    return {**header, "sha256": hashlib.sha256(canonical_json(header) + b"\n" + array.tobytes()).hexdigest()}
