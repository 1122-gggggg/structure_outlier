"""Tests of the new inference/evaluation boundary, including adversarial edge cases."""

from __future__ import annotations

import json
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import torch

from indoor import seed_id, subsample
from indoor_data import SCENES, labels, registration_error, OUTPUT
from proposal_control import host_nms
from replay import OUT, sol, syn
from src import registration_v2 as v2
from src.shortlist import choose, diverse_order, rankings


def test_zero_singleton_and_ties():
    assert v2.maximin(torch.empty(0, 0), torch.empty(0)).index is None
    only = v2.maximin(torch.zeros(1, 1), torch.zeros(1))
    assert only.index == 0 and not only.strict_winner and only.normalized_margin is None
    tie = v2.maximin(torch.zeros(3, 3), torch.ones(3))
    assert tie.index == 0 and not tie.strict_winner
    cyclic = torch.tensor([[0.0, 1.0, -1.0], [-1.0, 0.0, 1.0], [1.0, -1.0, 0.0]])
    assert not v2.maximin(cyclic, torch.ones(3)).strict_winner
    with pytest.raises(ValueError):
        v2.maximin(torch.ones(2, 2), torch.ones(2))


def test_lexicographic_condorcet_guarantee():
    m = torch.tensor([[0.0, 1e-5, 1e-5], [-1e-5, 0.0, 100.0], [-1e-5, -100.0, 0.0]])
    for perm in ([0, 1, 2], [1, 0, 2], [2, 1, 0]):
        out = v2.maximin(m[perm][:, perm], torch.ones(3))
        assert perm[out.index] == 0 and out.strict_winner and out.worst_margin > 0
    with pytest.raises(ValueError):
        v2.maximin(torch.tensor([[float("nan")]]), torch.zeros(1))


def cloud(seed=413, n=75):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((n, 3), generator=g)
    norm = torch.nn.functional.normalize(torch.randn((n, 3), generator=g), dim=1)
    feat = torch.nn.functional.normalize(torch.randn((n, 9), generator=g), dim=1)
    return dict(
        pts_kp=x,
        n_kp_of=norm,
        f_kp=feat,
        pts_eval=x,
        n_eval_of=norm,
        f_eval_si=feat,
        kappa_int=torch.ones(n),
    )


def test_verifier_ignores_global_rng_and_rejected_singleton():
    s = cloud()
    c = torch.eye(4).repeat(3, 1, 1)
    c[:, 0, 3] = torch.tensor([20.0, 0.0, -7.0])
    left = v2.verify(c, s, s, 0.12, 0.12, ablations=True)
    torch.manual_seed(5544)
    right = v2.verify(c, s, s, 0.12, 0.12, ablations=True)
    assert left["picks"] == right["picks"] and left["selection"] == right["selection"]
    assert all(ix == 1 for ix in left["picks"].values())
    assert v2.verify(c[:1], s, s, 0.12, 0.12)["selection"].normalized_margin is None
    assert not v2.verify(c[:0], s, s, 0.12, 0.12)["picks"]
    assert v2.bandwidth(s["f_kp"], s["f_kp"][:10]) == v2.bandwidth(
        s["f_kp"][:10], s["f_kp"]
    )


def test_twenty_poses_retained_and_index_trace():
    s = cloud()
    c = torch.eye(4).repeat(20, 1, 1)
    c[:, 0, 3] = torch.arange(20) + 20
    snap, keep = v2.refine(c, torch.arange(20, dtype=torch.float32), s, s, 0.12)
    assert torch.equal(snap, c) and keep.tolist() == list(reversed(range(20)))
    assert len(v2.refine(c, torch.ones(20), s, s, 0.12, budget=16)[1]) == 16


def test_propose_cpu_restores_random_state():
    x = cloud()
    old = torch.get_rng_state()
    a, s, info = v2.propose(x, x, 234, budget=4)
    assert torch.equal(torch.get_rng_state(), old)
    assert info["seed"] == 234 and 1 <= len(a) <= 4
    assert torch.isfinite(s).all()
    assert sol.pose_error(a[0], np.eye(4))[1] < 1e-4


def test_official_rotation_direction_and_zero_info():
    rng = np.random.default_rng(45)
    g = syn.random_se3(rng)
    test = g.copy()
    delta = np.eye(4)
    delta[:3, :3] = Rotation.from_rotvec(np.array([0.12, -0.09, 0.01])).as_matrix()
    delta[:3, 3] = [0.01, 0.07, 0.13]
    test = g @ delta
    # Nonzero translation-rotation coupling distinguishes quaternion signs.
    a = rng.normal(size=(9, 6))
    info = a.T @ a
    v = np.r_[delta[:3, 3], Rotation.from_matrix(delta[:3, :3]).as_quat()[:3]]
    expected = v @ info @ v / info[0, 0]
    assert registration_error(test, g, info) == pytest.approx(expected)
    assert registration_error(np.stack([test, g]), g, info) == pytest.approx(
        [expected, 0.0]
    )
    assert registration_error(g, g, np.zeros((6, 6))) > 0.04
    half = np.diag([-1.0, -1.0, 1.0, 1.0])
    assert registration_error(half, np.eye(4), np.eye(6)) == pytest.approx(1.0)
    assert registration_error(
        np.stack([half, half]), np.eye(4), np.eye(6)
    ) == pytest.approx([1.0, 1.0])


def test_control_seeds_unique_and_point_sampling_without_replacement():
    if not (OUTPUT / "3DLoMatch").is_dir():
        pytest.skip("optional public metadata")
    seen = set()
    size = shared = nonadj = 0
    for s, scene in enumerate(SCENES):
        _, pairs = labels(scene)
        for (i, j), row in pairs.items():
            seed = seed_id(s, i, j)
            assert seed not in seen
            seen.add(seed)
            size += len(row["info"])
            shared += int(len(row["info"]) == 2)
            if j > i + 1:
                nonadj += len(row["info"])
    assert (len(seen), size, shared, nonadj) == (3304, 3404, 100, 3005)
    idx = subsample(np.arange(3000), 1000, np.random.default_rng(413))
    assert len(np.unique(idx)) == len(idx) == 1000 and np.all(np.diff(idx) > 0)


def test_cpu_nms_and_rankings():
    rng = np.random.default_rng(584)
    p = np.stack([syn.random_se3(rng) for _ in range(400)])
    p[1:10] = p[0]
    s = rng.random(400)
    order = np.argsort(-s)
    assert np.array_equal(choose(p, order), host_nms(p, s))
    masks = dict(rankings(s, s + 1, 42))
    assert set(masks["logdet"]) == set(range(400))
    assert len(masks["rarity"]) == len(masks["subset_0"]) == 160
    assert np.array_equal(
        diverse_order(np.array([5.0, 4.0, 2.0, 1.0]), np.array([0, 0, 1, 1])),
        [0, 2, 1, 3],
    )
    for k in ("balance_fit", "balance_seed", "balance_four", "balance_random"):
        assert sorted(masks[k]) == list(range(400))


def test_archived_stage_isolation_if_available():
    filename = OUT / "proposal_pair_flags.json"
    if not filename.exists():
        pytest.skip("requires saved ETH trace")
    d = json.loads(filename.read_text())
    assert len(d) == 713
    for row in d.values():
        for r in row.values():
            assert r["pre_reproduced"] and r["cap16_reproduced"]
            assert not r["full"] or r["nms20"]
            assert not r["cap16"] or r["nms20"]
