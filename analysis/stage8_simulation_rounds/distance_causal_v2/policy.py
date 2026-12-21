"""Decisions consume only preselected agents' features and paired validation losses."""
import numpy as np

def relative_distance(distance):
    values = np.asarray(distance, dtype=float).reshape(-1, 8)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('invalid distances')
    return (values / (values.mean(axis=1, keepdims=True) + 1e-10)).ravel()

def reason(rank, relative, score, delta, config):
    if not np.isfinite([relative, score, delta]).all():
        raise ValueError('nonfinite audit evidence')
    if rank == 1 and relative > config['distance_cut']:
        return 'distance'
    if delta > 0 and score > config['fusion_cut']:
        return 'counterfactual'
    return 'keep'

def strict_cut(values, allowed, ceiling):
    values = sorted(map(float, values), reverse=True)
    if not values:
        return ceiling
    if len(values) <= allowed:
        return 0.
    return values[allowed]
