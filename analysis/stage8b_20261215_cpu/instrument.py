"""Scratch checkout only. Add observational diagnostics to the archived CoBRA filter."""
from pathlib import Path
import hashlib
p=Path('biscotti/DistSys/our_defense_aggregator.py')
assert hashlib.sha256(p.read_bytes()).hexdigest()=='5d1142039e9920a40855270600e0db42e10921b1b1d2ae08ac8da14c07b99d46'
s=p.read_text().replace('def run_hdbscan_filter(flat_qvals, mode_tag=""):', 'def run_hdbscan_filter(flat_qvals, mode_tag="", diagnostics=None):')
at=s.index('    return accepted_indices, V_mask, labels, d_all, mean_safe_dist, tau_comp, tau_dev')
s=s[:at]+'''    if diagnostics is not None:
        rows = []
        for k in unique_clusters:
            ids = np.flatnonzero(labels == k).tolist()
            comp = float(euclidean_distances(flat_qvals[ids]).max())
            dev = float(d_all[ids].mean())
            row = dict(label=int(k), size=len(ids), agent_ids=ids,
                       accepted_agent_ids=[i for i in ids if i in accepted_indices],
                       compactness_score=comp, deviation_score=dev)
            if len(ids) > max_malicious_cluster_size:
                reason = "size_above_threshold"
            else:
                tight, far = comp < tau_comp, dev > tau_dev
                row.update(is_compact=tight, is_deviant=far)
                reason = ("safe_reference" if ids == safe_indices else
                          "compact_and_deviant" if tight and far else
                          "not_compact" if far else "not_deviant" if tight else
                          "not_compact_and_not_deviant")
            rows.append(dict(row, reason=reason))
        diagnostics.update(labels=labels.tolist(), noise_agent_ids=noise_indices,
            safe_reference_ids=safe_indices, cluster_size_threshold=max_malicious_cluster_size,
            compactness_threshold=tau_comp, deviation_threshold=tau_dev,
            mean_safe_dist=mean_safe_dist, clusters=rows,
            fallback_accepted_agent_id=None if V_mask.any() else accepted_indices[0],
            agent_decisions=["Accepted" if i in accepted_indices else "Rejected" for i in range(n_agents)])
'''+s[at:]
with p.with_suffix('.py.observed').open('x') as f:
    f.write(s)
