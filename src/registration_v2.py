"""Auditable registration components for the revised protocol.

The original Day-1 code stays frozen. This module contains no ground-truth
arguments. A separation score only describes competition inside the given pool.
"""

from __future__ import annotations

from dataclasses import dataclass
import torch

from src import doppelgangers_3d as dg
from src import solvers as sol


@dataclass(frozen=True)
class Selection:
    index: int | None
    worst_margin: float | None
    normalized_margin: float | None
    strict_winner: bool


@torch.no_grad()
def maximin(margins: torch.Tensor, support: torch.Tensor) -> Selection:
    """Maximize the worst off-diagonal margin, then the mean, then input order.

    For a skew-symmetric matrix, a strict pairwise winner has positive minimum
    margin. Every rival has a negative entry against that winner. A secondary
    comparison on *exact* ties therefore cannot overturn a strict winner.
    """
    k = len(margins)
    if margins.shape != (k, k) or support.shape != (k,):
        raise ValueError("Expect K by K margins and K support values")
    if not torch.isfinite(margins).all() or not torch.isfinite(support).all():
        raise ValueError("Non-finite evidence")
    if (support < 0).any() or not torch.allclose(
        margins, -margins.T, atol=1e-6, rtol=0
    ):
        raise ValueError("Expect nonnegative support and skew-symmetric margins")
    if k < 2:
        return Selection(0 if k else None, None, None, False)
    off = margins.clone()
    off.fill_diagonal_(torch.inf)
    worst = off.amin(1)
    mean = margins.mean(1)
    winner = int(mean.masked_fill(worst != worst.max(), -torch.inf).argmax())
    w = float(worst[winner])
    return Selection(winner, w, w / (float(support[winner]) + 1), w > 0)


@torch.no_grad()
def bandwidth(fx: torch.Tensor, fy: torch.Tensor) -> float:
    """Symmetric, deterministic variant of the median-distance heuristic."""

    def scale(f):
        if len(f) < 2:
            return 0.05
        idx = torch.linspace(0, len(f) - 1, min(len(f), 512), device=f.device).long()
        d = torch.cdist(f[idx], f[idx])
        return max(
            0.05, 0.5 * float(d[d.new_ones(d.shape, dtype=torch.bool).triu(1)].median())
        )

    return 0.5 * (scale(fx) + scale(fy))


@torch.no_grad()
def refine(modes, scores, src, tgt, tau, budget=20):
    """Expose every refinement outcome and original index. Default keeps up to 20."""
    if budget < 1 or len(scores) != len(modes):
        raise ValueError("Positive budget and one priority per pose required")
    snap = sol.basin_snap_gpu(
        modes,
        src["pts_eval"],
        src["n_eval_of"],
        tgt["pts_eval"],
        tgt["n_eval_of"],
        tau_d=tau,
        iters=6,
    )
    keep = sol.se3_nms(
        snap, scores, rot_thresh_deg=3.0, trans_thresh=0.20, top_k=budget
    )
    return snap, keep


@torch.no_grad()
def verify(c, src, tgt, tau, voxel, *, sigma=None, ablations=False):
    """Evaluate one immutable pool with identical geometry for all rules.

    Returns indices into c, raw score arrays and a relative selection margin.
    oracle information must be computed independently after inference.
    """
    if tau <= 0 or voxel <= 0 or (sigma is not None and sigma <= 0):
        raise ValueError("Positive lengths required")
    if c.ndim != 3 or c.shape[1:] != (4, 4) or not torch.isfinite(c).all():
        raise ValueError("Expect a finite K by 4 by 4 candidate array")
    if not len(c):
        return dict(
            picks={},
            scores={},
            selection=Selection(None, None, None, False),
            sigma=None,
        )
    if sigma is None:
        sigma = bandwidth(src["f_eval_si"], tgt["f_eval_si"])
    _, tcd = sol.run_sc2_pcr_tcd(c, src["pts_eval"], tgt["pts_eval"], tau)
    dirs = []
    for a, b, inv in ((src, tgt, False), (tgt, src, True)):
        K, _ = dg.compute_self_similarity_kernel(
            a["f_eval_si"], a["n_eval_of"], sigma_f=sigma
        )
        S, C, _, _, idx = dg._compute_directional_scores_and_contradictions(
            c,
            a["pts_eval"],
            a["n_eval_of"],
            b["pts_eval"],
            b["n_eval_of"],
            b["kappa_int"],
            tau,
            voxel,
            invert_poses=inv,
        )
        dirs.append((S, C, idx, K))
    sx, cx, ix, kx = dirs[0]
    sy, cy, iy, ky = dirs[1]
    paired = [(sx, cx, ix, sy, kx), (sy, cy, iy, sx, ky)]
    support = sx.sum(1) + sy.sum(1)
    values = {
        "tcd": tcd,
        "support": support,
        "net": support - 0.8 * (cx.sum(1) + cy.sum(1)),
        "static_rarity": sum(
            ((s - 0.8 * d) / (1 + 2 * K.square().sum(1))).sum(1) for s, d, _, K in dirs
        ),
    }

    def pairwise(**kw):
        return sum(dg._pairwise_margin_matrix(*a, **kw) for a in paired)

    M = pairwise()
    full = maximin(M, support)
    values["mean"] = M.mean(1)
    picks = {key: int(v.argmax()) for key, v in values.items()}
    picks["full"] = full.index
    if ablations:
        picks["no_penalty"] = maximin(pairwise(lambda_c=0.0), support).index
        picks["no_novelty"] = maximin(pairwise(gamma=0.0), support).index
        unattenuated = torch.zeros_like(M)
        for S, C, _, K in dirs:
            v = S @ K.square()
            w = 1 / (1 + 2 * torch.minimum(v[:, None], v[None, :]))
            u = S - 0.8 * C
            unattenuated += (w * (u[:, None] - u[None, :])).sum(-1)
        # Enforce antisymmetry after independent GPU reductions, as in the full rule.
        unattenuated = 0.5 * (unattenuated - unattenuated.T)
        picks["no_attenuation"] = maximin(unattenuated, support).index
    return dict(picks=picks, scores=values, selection=full, sigma=sigma)


@torch.no_grad()
def propose(src, tgt, seed, *, tau=0.12, many=False, budget=20):
    """Run the Day-1 generator with an isolated, recorded bandwidth seed."""
    device = src["pts_kp"].device
    if budget < 1 or min(len(src["pts_kp"]), len(tgt["pts_kp"])) < 3:
        raise ValueError("Need a positive budget and at least three points per scan")
    args = src["pts_kp"], src["f_kp"], tgt["pts_kp"], tgt["f_kp"]
    if many:
        x, y, s, t = sol.build_correspondences_entropy_topk(
            *args, max_k=3, ratio_gate=0.88, max_total=6000, device=device
        )
    else:
        x, y, s, t = sol.build_correspondences_gpu(*args, device=device)
    a, b, s2 = sol.build_compatibility_matrices(x, y, tau)
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        else:
            torch.random.default_generator.manual_seed(seed)
        modes, scores, info = dg.extract_submodular_modes(
            x,
            y,
            src["f_kp"][s],
            src["n_kp_of"][s],
            tgt["f_kp"][t],
            tgt["n_kp_of"][t],
            a,
            b,
            s2,
            inlier_thresh=tau,
            top_k_modes=budget,
        )
    return modes, scores, dict(info, n_corr=len(x), seed=seed)
