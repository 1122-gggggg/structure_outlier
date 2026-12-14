"""Executable checks of protocol, geometry and limits of the published claims."""

import json

import numpy as np
import pytest
import torch

from check_original import OUT, ROOT, auc, check_report, paired
from controlled import MULT, anchor_view, blind_tower, centers, select, tower
from replay import dg, sol, syn


def test_ties_and_undefined_auc():
    assert auc([False, True], [1, 1]) == 0.5
    assert auc([False, False], [1, 2]) is None
    assert auc([True, False, True], [2, 0, 1]) == 1
    assert paired([True, False, True], [False, True, True])["win"] == 1


def test_day1_tables():
    assert check_report(
        json.loads((ROOT / "results/eth_results.json").read_text()),
        json.loads((ROOT / "results/synthetic_phase_transition.json").read_text()),
    ) == [40, 40, 88]


@pytest.mark.parametrize("m,actual", list(zip(MULT, [2, 4, 5, 5, 9], strict=True)))
def test_centers_and_paired_generator(m, actual):
    assert len(np.unique(centers(m, False), axis=0)) == actual
    assert len(np.unique(centers(m, True), axis=0)) == m
    args = syn.generate_scenario_b(np.random.default_rng(2026), m)
    ref = tower(np.random.default_rng(2026), m, 70, False, False)
    assert all(np.array_equal(a, b) for a, b in zip(args, ref, strict=True))
    alt = tower(np.random.default_rng(2026), m, 70, False, True)
    assert all(np.array_equal(args[i], alt[i]) for i in [0, 2, 3, 4])
    assert np.array_equal(
        np.flatnonzero((args[1] != alt[1]).any(1)), np.arange(609, 689)
    )
    grid = tower(np.random.default_rng(2026), m, 70, True, False)
    assert all(np.array_equal(args[i], grid[i]) for i in [0, 2, 3, 4])
    if m < 6:
        assert np.array_equal(args[1], grid[1])


def test_noise_free_common_samples():
    x, y, gt, *_ = syn.generate_scenario_b(np.random.default_rng(0), 6, noise_std=0.0)
    y0 = (y[609:689] - gt[:3, 3]) @ gt[:3, :3]
    assert np.max(abs(x[609:689] - y0)) < 5e-6


def test_anchor_subsampling_and_shift():
    inp = syn.generate_scenario_a(np.random.default_rng(111), 8)
    a, b, t, *_ = inp
    x, y, *_ = anchor_view(inp, 0)
    assert len(a) - len(x) == len(b) - len(y) == 109
    x, y, *_ = anchor_view(inp, 109)
    assert np.array_equal(x, a) and np.array_equal(y, b)
    x, y, *_ = anchor_view(inp, 109, True)
    assert np.max(abs((y[-109:] - b[-109:]) - 2 * t[:3, 0])) < 3e-6


def test_blind_control_changes_label_not_inputs(monkeypatch):
    # Replace only the independent label RNG. Every observed input must be bit-identical.
    seed = 99123
    a, i, _ = blind_tower(seed, 8, False)
    rng = np.random.default_rng

    class Change:
        def integers(self, m):
            return (i + 1) % m

    monkeypatch.setattr(
        np.random,
        "default_rng",
        lambda s: Change() if s == seed + 1_000_000 else rng(s),
    )
    b, j, _ = blind_tower(seed, 8, False)
    assert i != j and not np.allclose(a[2], b[2])
    assert all(np.array_equal(a[k], b[k]) for k in [0, 1, 3, 4])


def test_single_bad_candidate_and_sixteen_cap():
    # Even 20 metres off, the single retained candidate is assigned exactly 1.
    t = torch.eye(4)[None]
    t[0, 0, 3] = 20.0
    pts = torch.zeros((3, 3))
    normals = torch.eye(3)
    f = torch.ones(3, 4)
    k = torch.ones(3)
    pose, diagnostics = dg.hodgerank_verify(
        t, pts, normals, f, k, pts, normals, f, k, do_basin_snap=False
    )
    assert (
        diagnostics["identifiability"] == 1.0
        and sol.pose_error(pose, np.eye(4))[1] == 20.0
    )
    hypotheses = t.repeat(20, 1, 1)
    hypotheses[:, 0, 3] = torch.arange(20) + 20.0
    _, diagnostics = dg.hodgerank_verify(
        hypotheses, pts, normals, f, k, pts, normals, f, k
    )
    assert len(diagnostics["candidates"]) == 16


def test_condorcet_counterexample():
    m = torch.tensor([[0.0, 1e-5, 1e-5], [-1e-5, 0.0, 100.0], [-1e-5, -100.0, 0.0]])
    assert torch.all(m[0, 1:] > 0)
    assert select(m) == 1
    # Exercise the actual tournament with an injected skew-symmetric margin.
    from unittest.mock import patch

    pts = torch.eye(3)
    poses = torch.eye(4).repeat(3, 1, 1)
    poses[:, 0, 3] = torch.arange(3)
    with patch.object(dg, "_pairwise_margin_matrix", side_effect=[m, m * 0]):
        best, _ = dg.hodgerank_verify(
            poses,
            pts,
            pts,
            pts,
            torch.ones(3),
            pts,
            pts,
            pts,
            torch.ones(3),
            do_basin_snap=False,
        )
    assert torch.equal(best, poses[1])


def test_gp_proxy_not_exact_posterior_and_kernel_can_be_singular():
    gamma, rho = 2.0, 0.5
    exact = 1 - rho**2 / (1 + 1 / gamma)
    proxy = 1 / (1 + gamma * rho**2)
    assert exact == pytest.approx(5 / 6) and proxy == pytest.approx(2 / 3)
    f = torch.ones(2, 3)
    n = torch.tensor([[1.0, 0, 0], [1.0, 0, 0]])
    K, _ = dg.compute_self_similarity_kernel(f, n, sigma_f=0.2)
    assert torch.linalg.matrix_rank(K) == 1
    assert torch.linalg.eigvalsh(torch.eye(2) + gamma * K).min() > 0


def test_sign_invariance_and_target_capacity():
    g = torch.Generator().manual_seed(340)
    p = torch.randn((90, 3), generator=g)
    n = torch.nn.functional.normalize(torch.randn((90, 3), generator=g), dim=1)
    flip = 2 * torch.randint(2, (90, 1), generator=g) - 1
    assert torch.allclose(
        syn.compute_sign_invariant_fpfh_gpu(p, n),
        syn.compute_sign_invariant_fpfh_gpu(p, n * flip),
    )
    z = torch.zeros(10, 3)
    S, *_ = dg._compute_directional_scores_and_contradictions(
        torch.eye(4)[None], z, n[:10], z[:1], n[:1], torch.ones(1), 0.12, 0.12
    )
    assert float(S.sum()) == pytest.approx(1.0, abs=1e-6)


def test_archived_replay_if_available():
    path = OUT / "replay_eth_18271.jsonl"
    if not path.exists():
        pytest.skip("Run replay.py eth to check captured poses")
    r = json.loads(path.read_text().splitlines()[0])
    for m, t in r["poses"].items():
        re, te = sol.pose_error(np.array(t), np.array(r["gt"]))
        assert re == pytest.approx(r["methods"][m]["re"], abs=1e-5)
        assert te == pytest.approx(r["methods"][m]["te"], abs=1e-6)
