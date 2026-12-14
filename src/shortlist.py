"""Pre-refinement shortlist controls. Each comparison uses one immutable seed bank.

Rows 0:200 are spectral fits and 200:400 are greedy fits. Within both
groups, the first 120 seeds are selected by degree and 80 by rarity.
"""

from __future__ import annotations
import numpy as np


def diverse_order(scores: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Round-robin by within-family rank, with score as secondary key."""
    order = np.argsort(-scores, kind="stable")
    rank = np.empty(len(scores), np.int64)
    for x in np.unique(group):
        indices = order[group[order] == x]
        rank[indices] = np.arange(len(indices))
    return np.lexsort((-scores, rank))


def choose(poses, order, *, k=20, rot=5.0, trans=0.35):
    """Suppress near duplicates in the supplied order. Same original SE(3) tests."""
    p = np.asarray(poses, dtype=np.float64)
    order = np.asarray(order, dtype=np.int64)
    if k < 1 or rot < 0 or trans < 0:
        raise ValueError("Positive k and nonnegative separation required")
    if not len(order):
        return np.empty(0, dtype=np.int64)
    r = p[:, :3, :3].reshape(-1, 9)
    t = p[:, :3, 3]
    cos = 1 + 2 * np.cos(np.deg2rad(rot))
    t2 = trans**2
    mask = np.ones(len(order), dtype=bool)
    result = []
    for i in range(min(k, len(order))):
        step = int(mask.argmax())
        if not mask[step]:
            break
        j = order[step]
        result.append(j)
        dt = t - t[j]
        close = ((r @ r[j]) >= cos) & (np.einsum("ij,ij->i", dt, dt) <= t2)
        mask &= ~close[order]
        mask[step] = False
    return np.array(result, dtype=np.int64)


def rankings(logdet, soft, seed):
    """No outcome labels or geometry are read by these priority functions."""
    assert len(logdet) == len(soft) == 400
    r = np.random.default_rng(seed)
    i = np.arange(400)
    gen = i // 200
    rare = (i % 200 >= 120).astype(np.int64)
    family = 2 * gen + rare
    ld = np.argsort(-logdet, kind="stable")
    # A descriptive redundancy discount. D<=W for a PSD unit-diagonal kernel
    # and gamma=2 because log(1+a)<=a. No guarantee about true poses follows.
    discounted = logdet**2 / np.maximum(soft, 1e-6)
    yield "logdet", ld
    yield "soft", np.argsort(-soft, kind="stable")
    yield "discounted", np.argsort(-discounted, kind="stable")
    yield "spectral", ld[gen[ld] == 0]
    yield "greedy", ld[gen[ld] == 1]
    yield "degree", ld[rare[ld] == 0]
    yield "rarity", ld[rare[ld] == 1]
    yield "balance_seed", diverse_order(logdet, rare)
    yield "balance_fit", diverse_order(logdet, gen)
    yield "balance_four", diverse_order(logdet, family)
    yield "balance_random", diverse_order(logdet, r.permutation(family))
    yield "random", r.permutation(i)
    # Uniform matched-size controls retain both fits for a random 80 of 200 seeds.
    for j in range(10):
        ix = r.choice(200, 80, replace=False)
        subset = np.zeros(200, bool)
        subset[ix] = True
        yield f"subset_{j}", ld[subset[ld % 200]]
