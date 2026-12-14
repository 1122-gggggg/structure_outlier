"""Regression tests for the top-conference research cleanup."""

import numpy as np
import torch

from refine_shortlist import evaluate, refine_selected
from shortlist_screen import screen_bank
from src.solvers import build_correspondences_entropy_topk


def test_ratio_topk_retains_exact_descriptor_ties_on_cpu():
    pts_x = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    pts_y = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    feat_x = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    feat_y = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    _, _, src, tgt = build_correspondences_entropy_topk(
        pts_x,
        feat_x,
        pts_y,
        feat_y,
        max_k=2,
        ratio_gate=0.9,
        max_total=10,
        device="cpu",
    )
    assert src.tolist() == [0, 0, 1]
    assert set(tgt[:2].tolist()) == {0, 1}
    assert tgt[2].item() == 2


def test_shortlist_screen_does_not_turn_oracle_into_a_pose_selector():
    bank = np.zeros((400, 14), dtype=np.float32)
    bank[:, :12] = np.eye(4, dtype=np.float32)[:3].reshape(1, 12)
    bank[:, 3] = np.arange(400)  # Distinct translations prevent NMS collapse.
    bank[:, 12] = np.linspace(400, 1, 400)
    bank[:, 13] = np.linspace(1, 400, 400)
    good = np.zeros(400, dtype=bool)
    good[5] = True

    result = screen_bank(bank, good, seed=123)
    assert result["logdet"] == {
        "coverage": True,
        "soft_pose": False,
        "logdet_pose": False,
    }
    assert len(result["all400"]) == 3


def test_refine_selected_preserves_indices_and_evaluates_after_inference():
    generator = torch.Generator().manual_seed(913)
    points = torch.randn((60, 3), generator=generator)
    normals = torch.nn.functional.normalize(
        torch.randn((60, 3), generator=generator), dim=1
    )
    features = torch.nn.functional.normalize(
        torch.randn((60, 9), generator=generator), dim=1
    )
    src = dict(
        pts_kp=points,
        n_kp_of=normals,
        f_kp=features,
        pts_eval=points,
        n_eval_of=normals,
        f_eval_si=features,
        kappa_int=torch.ones(60),
    )
    raw = torch.eye(4).repeat(400, 1, 1)
    raw[1:, 0, 3] = 20 + torch.arange(399, dtype=torch.float32)
    logdet = torch.arange(400, 0, -1, dtype=torch.float32)

    record = refine_selected(raw, logdet, [0, 1, 2, 3], src, src, "rank")
    flags = evaluate(record, raw.numpy(), np.eye(4))
    assert record["pre_indices"] == [0, 1, 2, 3]
    assert flags["pre_pool"] and flags["snap_pool"] and flags["final_pool"]
    assert flags["tcd"]
