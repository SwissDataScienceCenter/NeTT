"""Projection subsets: held-out splits and the pruning orders of the sparsity experiments.

All operations return deep copies of a mumott ``DataContainer`` with projections deleted
(``del dc.projections[i]`` cascades through geometry, data, diode and weights).
"""
from __future__ import annotations

import copy
from typing import List, Sequence, Tuple

import numpy as np


def subset(dc, keep: Sequence[int]):
    """Deep copy of ``dc`` that contains only the projections ``keep``."""
    keep = set(int(i) for i in keep)
    out = copy.deepcopy(dc)
    for i in sorted(set(range(len(dc.projections))) - keep, reverse=True):
        del out.projections[i]
    return out


def split_random(dc, fraction: float = 0.15, seed: int = 42):
    """(train, held): ``round(n * fraction)`` randomly chosen projections (>= 1) are held out. ``fraction=0`` holds out one."""
    n = len(dc.projections)
    idx = np.arange(n)
    np.random.default_rng(seed).shuffle(idx)
    n_held = max(1, int(round(n * fraction)))
    held, train = idx[:n_held], idx[n_held:]
    return subset(dc, train), subset(dc, held)


def split_hightilt(dc, tol_deg: float = 0.5):
    """(train, held): hold out *every* projection at the highest tilt (outer-angle) level.

    Training on the rest enlarges the missing cone by one tilt step; the held-out projections probe exactly the
    directions the data no longer constrain. Deterministic.
    """
    outer = np.degrees(np.asarray(dc.geometry.outer_angles, dtype=float))
    held = np.where(outer >= outer.max() - tol_deg)[0]
    train = np.setdiff1d(np.arange(len(outer)), held)
    return subset(dc, train), subset(dc, held)


def split(dc, mode: str = "random", fraction: float = 0.15, seed: int = 42):
    """``mode``: ``"random"`` (default) | ``"hightilt"`` | ``"none"`` (train on everything, held = 1 random projection)."""
    if mode == "random":
        return split_random(dc, fraction, seed)
    if mode == "hightilt":
        return split_hightilt(dc)
    if mode == "none":
        return split_random(dc, 0.0, seed)
    raise ValueError(f"holdout mode must be 'random', 'hightilt' or 'none', got {mode!r}")


# --------------------------------------------------------------------------------------------------------
# Sparsity experiment: nested projection subsets at 100, 90, ..., 20 % of the original count.
# --------------------------------------------------------------------------------------------------------

def projection_unit_vectors(geometry) -> np.ndarray:
    """``(n, 3)`` unit vectors, azimuth = inner angle, elevation = outer angle (tilt)."""
    inner = np.asarray(geometry.inner_angles, dtype=float)
    outer = np.asarray(geometry.outer_angles, dtype=float)
    return np.column_stack([np.cos(outer) * np.cos(inner), np.cos(outer) * np.sin(inner), np.sin(outer)])


def random_removal_order(n_total: int, seed: int = 0) -> np.ndarray:
    """One fixed permutation; removing a prefix of it gives nested subsets."""
    return np.random.default_rng(seed).permutation(n_total).astype(int)


def maxmin_addition_order(geometry, seed_index: int = 0) -> np.ndarray:
    """Greedy farthest-point (Max-Min) *addition* order: each next projection maximises its minimal angular
    distance to those already chosen (Wang, Nielsen & Liebi, dynamic sampling for SAXS-TT). Every prefix is a
    near-uniform sampling of the accessible orientations."""
    xyz = projection_unit_vectors(geometry)
    dots = np.clip(xyz @ xyz.T, -1.0, 1.0)
    ang = np.arccos(dots)
    order: List[int] = [seed_index]
    min_dist = ang[seed_index].copy()
    min_dist[seed_index] = -1.0
    for _ in range(1, len(xyz)):
        nxt = int(np.argmax(min_dist))
        order.append(nxt)
        np.minimum(min_dist, ang[nxt], out=min_dist)
        min_dist[nxt] = -1.0
    return np.array(order, dtype=int)


def pruning_levels(n_total: int, step_pct: float = 10.0, min_pct: float = 20.0) -> List[Tuple[int, int]]:
    """``[(level_pct, n_removed), ...]`` from 100 % down to ``min_pct``; steps are a fixed fraction of the *original* count."""
    n_steps = round((100.0 - min_pct) / step_pct)
    return [(round(100.0 - k * step_pct), round(k * step_pct / 100.0 * n_total)) for k in range(n_steps + 1)]


def pruned(dc, strategy: str, level_pct: int, step_pct: float = 10.0, min_pct: float = 20.0):
    """Subset of ``dc`` at ``level_pct`` % of its projections.

    ``strategy``: ``"maxmin"`` | ``"random"`` (seed 0) | ``"random<k>"`` (seed k, e.g. ``random2``). Subsets are
    nested across levels.
    """
    n = len(dc.projections)
    # fixed fraction of the ORIGINAL count per step (same rule as pruning_levels, also valid below min_pct, e.g. level 10)
    n_removed = round(round((100 - level_pct) / step_pct) * step_pct / 100.0 * n)
    if strategy == "maxmin":
        # removal order = reversed addition order: removing the last r additions keeps the first n - r
        removal = maxmin_addition_order(dc.geometry)[::-1]
    elif strategy.startswith("random"):
        seed = int(strategy[len("random"):] or 0)
        removal = random_removal_order(n, seed)
    else:
        raise ValueError(f"unknown pruning strategy {strategy!r}")
    keep = sorted(set(range(n)) - set(int(i) for i in removal[:n_removed]))
    return subset(dc, keep)
