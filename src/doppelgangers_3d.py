import numpy as np
import torch
from src.solvers import weighted_svd, se3_nms, basin_snap_gpu


@torch.no_grad()
def compute_self_similarity_kernel(
    feats: torch.Tensor,
    normals: torch.Tensor,
    alpha: float = 0.15,
    sigma_f: float | None = None,
) -> tuple[torch.Tensor, float]:
    """
    Strictly PSD normal-coupled self-similarity kernel:
      K(i, j) = exp(-||f_i - f_j||^2 / sigma_f^2) * (alpha + (1 - alpha) * <n_i, n_j>^2).
    """
    n = feats.shape[0]
    if sigma_f is None:
        m_sub = min(n, 512)
        idx = torch.randperm(n, device=feats.device)[:m_sub]
        f_sub = feats[idx]
        d_sub = torch.cdist(f_sub, f_sub)
        # Upper triangle nonzero pairs
        tri = d_sub[torch.triu(torch.ones_like(d_sub, dtype=torch.bool), diagonal=1)]
        med = float(torch.median(tri).item()) if tri.numel() > 0 else 1.0
        sigma_f = max(0.5 * med, 0.05)

    # For L2-normalized features, ||f_i - f_j||^2 = 2 - 2 <f_i, f_j>
    # Using cdist^2 directly handles arbitrary norms safely
    d2 = torch.cdist(feats, feats).pow_(2)
    k_feat = torch.exp(-d2 / (sigma_f * sigma_f))
    ndot = normals @ normals.t()
    k_norm = alpha + (1.0 - alpha) * (ndot * ndot)
    K = k_feat * k_norm
    K = 0.5 * (K + K.t())
    K.diagonal().fill_(1.0)
    return K, sigma_f


@torch.no_grad()
def extract_submodular_modes(
    X: torch.Tensor,
    Y: torch.Tensor,
    fX: torch.Tensor,
    nX: torch.Tensor,
    fY: torch.Tensor,
    nY: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    S2: torch.Tensor,
    inlier_thresh: float = 0.12,
    gamma: float = 2.0,
    alpha_norm: float = 0.15,
    num_seeds_std: int = 120,
    num_seeds_uniq: int = 80,
    cand_pool_size: int = 50,
    clique_max_len: int = 30,
    top_k_modes: int = 20,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """
    Stage 1: Submodular GP Log-Det Mode Extraction.
    Returns (modes_nms [K, 4, 4], scores_nms [K], info dict).
    """
    n = X.shape[0]
    device = X.device

    Kx, sigma_fx = compute_self_similarity_kernel(fX, nX, alpha=alpha_norm)
    Ky, _ = compute_self_similarity_kernel(fY, nY, alpha=alpha_norm, sigma_f=sigma_fx)
    K_pair = 0.5 * (Kx + Ky)  # Strictly PSD [N, N]
    multiplicity = K_pair.sum(dim=1).clamp(min=1.0)  # [N]

    # Hybrid Diverse Seeding: 100 top S2 degree + 100 top uniqueness-normalized S2 degree
    deg = S2.sum(dim=1)
    k1 = min(num_seeds_std, n)
    _, seeds1 = torch.topk(deg, k=k1)

    uniq_score = deg / (multiplicity ** 0.75)
    uniq_score[seeds1] = -1e9
    k2 = min(num_seeds_uniq, max(0, n - k1))
    if k2 > 0:
        _, seeds2 = torch.topk(uniq_score, k=k2)
        seeds = torch.cat([seeds1, seeds2], dim=0)
    else:
        seeds = seeds1
    k_s = seeds.shape[0]

    # Candidate pool per seed: seed itself at pos 0 + top (cand_pool_size - 1) compatible neighbors
    m_pool = min(cand_pool_size, n)
    S2_seed = S2[seeds].clone()
    row_s = torch.arange(k_s, device=device)
    S2_seed[row_s, seeds] = 1e12  # guarantee seed is index 0
    _, pool_idx = torch.topk(S2_seed, k=m_pool, dim=1)  # [Ks, m_pool]

    # Gather submatrices S2_sub, K_sub, and B_sub -> [Ks, m_pool, m_pool]
    r_exp = pool_idx.unsqueeze(2).expand(-1, m_pool, m_pool)
    c_exp = pool_idx.unsqueeze(1).expand(-1, m_pool, m_pool)
    S2_sub = S2[r_exp, c_exp]
    K_sub = K_pair[r_exp, c_exp]
    B_sub = B[r_exp, c_exp] > 0.5  # [Ks, m_pool, m_pool]

    # 8 power iterations for local spectral support weights
    v = torch.ones((k_s, m_pool, 1), device=device, dtype=torch.float32)
    for _ in range(8):
        v = torch.bmm(S2_sub, v)
        v_norm = torch.linalg.norm(v, dim=1, keepdim=True).clamp(min=1e-8)
        v = v / v_norm
    v_w = v.squeeze(-1).clamp(min=0.0)
    v_w = v_w / v_w.max(dim=1, keepdim=True)[0].clamp(min=1e-6)

    k_spec = min(30, m_pool)
    T_spec = weighted_svd(X[pool_idx[:, :k_spec]], Y[pool_idx[:, :k_spec]], v_w[:, :k_spec].clamp(min=1e-5))

    # Spectral-weighted submodular clique expansion
    seed_compat = B_sub[:, 0, :].clone()
    seed_compat[:, 0] = True
    w_pool = v_w * seed_compat.float()
    w_pool[:, 0] = 1.0

    # Build M = I + gamma * W^{1/2} K_sub W^{1/2}
    w_sqrt = torch.sqrt(w_pool).unsqueeze(2)
    M = gamma * (w_sqrt * K_sub * w_sqrt.transpose(1, 2))
    M[:, torch.arange(m_pool), torch.arange(m_pool)] += 1.0

    # Vectorized exact greedy submodular clique expansion via Schur complement
    P = M.clone()
    selected_mask = torch.zeros((k_s, m_pool), device=device, dtype=torch.bool)
    selected_mask[:, 0] = True
    compat_mask = seed_compat.clone()
    compat_mask[:, 0] = False

    # Pivot on seed (index 0)
    piv0 = P[:, :, 0]
    denom0 = P[:, 0, 0].clamp(min=1e-6)
    P = P - (piv0.unsqueeze(2) * piv0.unsqueeze(1)) / denom0.view(k_s, 1, 1)

    diag_idx = torch.arange(m_pool, device=device)
    max_steps = min(clique_max_len - 1, m_pool - 1)
    for _ in range(max_steps):
        diag_p = P[:, diag_idx, diag_idx]  # [Ks, m_pool]
        # Candidate must be mutually compatible, unselected, and give positive info gain
        cand_ok = compat_mask & (~selected_mask) & (diag_p > 1.0 + 1e-4)
        if not cand_ok.any():
            break
        scores_step = torch.where(cand_ok, diag_p, torch.full_like(diag_p, -1.0))
        best_j = torch.argmax(scores_step, dim=1)  # [Ks]
        has_choice = cand_ok[row_s, best_j]
        selected_mask[row_s[has_choice], best_j[has_choice]] = True
        compat_mask = compat_mask & torch.where(
            has_choice.unsqueeze(1), B_sub[row_s, best_j, :], torch.zeros_like(compat_mask)
        )
        # Rank-1 Schur complement update for active seeds
        piv = P[row_s, :, best_j]
        denom = P[row_s, best_j, best_j].clamp(min=1e-6)
        upd = (piv.unsqueeze(2) * piv.unsqueeze(1)) / denom.view(k_s, 1, 1)
        P = torch.where(has_choice.view(k_s, 1, 1), P - upd, P)

    # Fit weighted SVD on each seed's selected submodular clique + combine with pure spectral poses
    w_clq = torch.where(selected_mask, w_pool, torch.zeros_like(w_pool))
    T_clq = weighted_svd(X[pool_idx], Y[pool_idx], w_clq)  # [Ks, 4, 4]
    T_all = torch.cat([T_spec, T_clq], dim=0)
    k_all = T_all.shape[0]

    # Global compatible inlier set refinement & Submodular Log-Det Scoring
    tau2 = float(inlier_thresh * inlier_thresh)
    Xt = X.t().unsqueeze(0)
    Xp = (torch.matmul(T_all[:, :3, :3], Xt) + T_all[:, :3, 3:4]).transpose(1, 2)  # [2*Ks, N, 3]
    r2 = ((Xp - Y.unsqueeze(0)) ** 2).sum(dim=-1)
    w_glob = torch.clamp(1.0 - r2 / tau2, min=0.0)
    valid_ref = (w_glob > 0).sum(dim=1) >= 3
    w_safe = torch.where(valid_ref.unsqueeze(1), w_glob, torch.ones_like(w_glob))
    T_ref = weighted_svd(
        X.unsqueeze(0).expand(k_all, -1, -1),
        Y.unsqueeze(0).expand(k_all, -1, -1),
        w_safe,
    )
    T_ref = torch.where(valid_ref.view(k_all, 1, 1), T_ref, T_all)

    # Recompute residuals for refined poses and score top-150 inliers with batched slogdet
    Xp_ref = (torch.matmul(T_ref[:, :3, :3], Xt) + T_ref[:, :3, 3:4]).transpose(1, 2)
    r2_ref = ((Xp_ref - Y.unsqueeze(0)) ** 2).sum(dim=-1)
    w_ref = torch.clamp(1.0 - r2_ref / tau2, min=0.0)

    k_eval = min(150, n)
    w_top, idx_top = torch.topk(w_ref, k=k_eval, dim=1)  # [Ks, k_eval]
    rt = idx_top.unsqueeze(2).expand(-1, k_eval, k_eval)
    ct = idx_top.unsqueeze(1).expand(-1, k_eval, k_eval)
    K_top = K_pair[rt, ct]
    wt_sqrt = torch.sqrt(w_top).unsqueeze(2)
    M_top = gamma * (wt_sqrt * K_top * wt_sqrt.transpose(1, 2))
    M_top[:, torch.arange(k_eval), torch.arange(k_eval)] += 1.0
    _, logdet = torch.linalg.slogdet(M_top)
    sub_scores = 0.5 * logdet  # [Ks]

    keep = se3_nms(T_ref, sub_scores, rot_thresh_deg=5.0, trans_thresh=0.35, top_k=top_k_modes)
    return T_ref[keep], sub_scores[keep], {
        "sigma_f": sigma_fx,
        "mean_multiplicity": float(multiplicity.mean().item()),
        "max_multiplicity": float(multiplicity.max().item()),
    }


@torch.no_grad()
def _compute_directional_scores_and_contradictions(
    poses: torch.Tensor,
    pts_src: torch.Tensor,
    normals_src: torch.Tensor,
    pts_tgt: torch.Tensor,
    normals_tgt: torch.Tensor,
    kappa_tgt: torch.Tensor,
    tau_d: float,
    v_eval: float,
    range_map_tgt: dict | None = None,
    invert_poses: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute surface-normalized alignment S [K, M], contradictions C_manifold, C_ray [K, M],
    and nearest-neighbor indices NN [K, M] for K poses.
    """
    k = poses.shape[0]
    m = pts_src.shape[0]
    m_tgt = pts_tgt.shape[0]
    device = pts_src.device

    S = torch.zeros((k, m), device=device, dtype=torch.float32)
    C_man = torch.zeros((k, m), device=device, dtype=torch.float32)
    C_ray = torch.zeros((k, m), device=device, dtype=torch.float32)
    NN = torch.zeros((k, m), device=device, dtype=torch.long)

    sigma_par2 = 2.0 * ((1.5 * v_eval) ** 2)
    tau_d2 = float(tau_d * tau_d)

    for idx in range(k):
        T = poses[idx]
        if invert_poses:
            R = T[:3, :3].t()
            t = -(R @ T[:3, 3])
        else:
            R = T[:3, :3]
            t = T[:3, 3]

        p = (pts_src @ R.t()) + t  # [M, 3]
        n_rot = normals_src @ R.t()  # [M, 3]

        dmat = torch.cdist(p, pts_tgt)
        min_d, nn_idx = torch.min(dmat, dim=1)
        NN[idx] = nn_idx
        y_nn = pts_tgt[nn_idx]
        ny_nn = normals_tgt[nn_idx]
        kap_nn = kappa_tgt[nn_idx]

        diff = p - y_nn
        d_perp = (diff * ny_nn).sum(dim=1).abs()
        d_par2 = (min_d * min_d - d_perp * d_perp).clamp(min=0.0)
        a_norm = (n_rot * ny_nn).sum(dim=1).abs().clamp(0.0, 1.0)

        # Alignment score s_k(x) with smooth 1-unit target surface capacity cap
        in_align = min_d < (2.0 * tau_d)
        s_val = torch.exp(-(min_d * min_d) / tau_d2) * (0.3 + 0.7 * (a_norm * a_norm))
        s_raw = torch.where(in_align, s_val, torch.zeros_like(s_val))
        occ_sum = torch.zeros(m_tgt, device=device, dtype=torch.float32)
        occ_sum.scatter_add_(0, nn_idx, s_raw)
        S[idx] = s_raw / occ_sum[nn_idx].clamp(min=1.0)

        # Origin-free manifold interior contradiction c_k^manifold(x)
        in_interior = (kap_nn >= 0.75) & (min_d < 6.0 * tau_d)
        pen_perp = ((d_perp - tau_d).clamp(min=0.0)) / tau_d
        pen_norm = torch.where(min_d < 1.5 * tau_d, (0.5 - a_norm).clamp(min=0.0), torch.zeros_like(a_norm))
        pen = (pen_perp + pen_norm).clamp(0.0, 1.0)
        c_m = kap_nn * torch.exp(-d_par2 / sigma_par2) * pen
        C_man[idx] = torch.where(in_interior, c_m, torch.zeros_like(c_m))

        # Optional origin-aware spherical ray penetration c_k^ray(x)
        if range_map_tgt is not None:
            orig = range_map_tgt["origin"]
            d_vec = p - orig
            r_p = torch.linalg.norm(d_vec, dim=1)
            valid_rp = r_p > 0.2
            az = torch.atan2(d_vec[:, 1], d_vec[:, 0])
            el = torch.asin((d_vec[:, 2] / r_p.clamp(min=1e-4)).clamp(-1.0, 1.0))
            n_az = range_map_tgt["n_az"]
            n_el = range_map_tgt["n_el"]
            ia = (((az + np.pi) / (2.0 * np.pi)) * n_az).long().clamp(0, n_az - 1)
            ie = (((el + 0.5 * np.pi) / np.pi) * n_el).long().clamp(0, n_el - 1)
            obs = range_map_tgt["observed_2d"][ie, ia]
            r_obs = range_map_tgt["min_range_2d"][ie, ia]
            margin = 1.5 * tau_d
            pen_ray = ((r_obs - margin - r_p) / (2.0 * tau_d)).clamp(0.0, 1.0)
            C_ray[idx] = torch.where(valid_rp & obs & (r_p < r_obs - margin), pen_ray, torch.zeros_like(pen_ray))

    C_comb = torch.maximum(C_man, C_ray) if range_map_tgt is not None else C_man
    return S, C_comb, C_man, C_ray, NN


@torch.no_grad()
def _pairwise_margin_matrix(
    S_src: torch.Tensor,
    C_src: torch.Tensor,
    NN_src: torch.Tensor,
    S_tgt: torch.Tensor,
    K_src: torch.Tensor,
    gamma: float = 2.0,
    lambda_c: float = 0.8,
) -> torch.Tensor:
    """
    Vectorized computation of directional pairwise net margin matrix M [K, K] = -M^T
    using symmetric pullback common-core attenuator & cross-hypothesis GP novelty.
    """
    k, m = S_src.shape
    if k <= 1:
        return torch.zeros((k, k), device=S_src.device, dtype=torch.float32)

    pb_p = S_src.unsqueeze(1) * S_tgt[:, NN_src].permute(1, 0, 2)
    pb_q = S_src.unsqueeze(0) * S_tgt[:, NN_src]
    alpha_eff = torch.maximum(S_src.unsqueeze(1) * S_src.unsqueeze(0), torch.maximum(pb_p, pb_q))

    cov_k = S_src @ (K_src * K_src)  # [K, M], O(K * M^2)
    nu = 1.0 / (1.0 + gamma * torch.minimum(cov_k.unsqueeze(1), cov_k.unsqueeze(0)))
    w_pq = (1.0 - alpha_eff) * nu

    net_u = S_src - lambda_c * C_src
    M_dir = (w_pq * (net_u.unsqueeze(1) - net_u.unsqueeze(0))).sum(dim=-1)
    return 0.5 * (M_dir - M_dir.t())


@torch.no_grad()
def hodgerank_verify(
    poses: torch.Tensor,
    X_eval: torch.Tensor,
    nX_eval: torch.Tensor,
    fX_eval: torch.Tensor,
    kappa_X: torch.Tensor,
    Y_eval: torch.Tensor,
    nY_eval: torch.Tensor,
    fY_eval: torch.Tensor,
    kappa_Y: torch.Tensor,
    tau_d: float = 0.12,
    v_eval: float = 0.12,
    gamma: float = 2.0,
    lambda_c: float = 0.8,
    alpha_norm: float = 0.15,
    sigma_f: float | None = None,
    range_map_X: dict | None = None,
    range_map_Y: dict | None = None,
    do_basin_snap: bool = True,
    pre_scores: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict]:
    """
    Stage 2: Optional Basin Snapping + NMS -> Bidirectional GP-Novelty Condorcet-Maximin Tournament.
    Returns (best_pose [4, 4], diagnostics dict).
    """
    device = X_eval.device
    if poses.shape[0] == 0:
        return torch.eye(4, device=device, dtype=torch.float32), {
            "identifiability": 0.0,
            "num_modes": 0,
        }

    cand = poses
    if do_basin_snap:
        cand = basin_snap_gpu(cand, X_eval, nX_eval, Y_eval, nY_eval, tau_d=tau_d, iters=6)
        nms_prio = pre_scores if pre_scores is not None else torch.arange(cand.shape[0], 0, -1, device=device, dtype=torch.float32)
        keep = se3_nms(cand, nms_prio, rot_thresh_deg=3.0, trans_thresh=0.20, top_k=16)
        cand = cand[keep]

    k = cand.shape[0]
    if k == 1:
        return cand[0], {
            "identifiability": 1.0,
            "num_modes": 1,
            "theta": np.array([0.0]),
            "candidates": cand,
        }

    Kx_eval, sig = compute_self_similarity_kernel(fX_eval, nX_eval, alpha=alpha_norm, sigma_f=sigma_f)
    Ky_eval, _ = compute_self_similarity_kernel(fY_eval, nY_eval, alpha=alpha_norm, sigma_f=sig)

    Sx, Cx, Cx_man, Cx_ray, NNx = _compute_directional_scores_and_contradictions(
        cand, X_eval, nX_eval, Y_eval, nY_eval, kappa_Y, tau_d, v_eval,
        range_map_tgt=range_map_Y, invert_poses=False,
    )
    Sy, Cy, Cy_man, Cy_ray, NNy = _compute_directional_scores_and_contradictions(
        cand, Y_eval, nY_eval, X_eval, nX_eval, kappa_X, tau_d, v_eval,
        range_map_tgt=range_map_X, invert_poses=True,
    )

    M_xy = _pairwise_margin_matrix(Sx, Cx, NNx, Sy, Kx_eval, gamma=gamma, lambda_c=lambda_c)
    M_yx = _pairwise_margin_matrix(Sy, Cy, NNy, Sx, Ky_eval, gamma=gamma, lambda_c=lambda_c)
    M = M_xy + M_yx

    # Simpson-Kramer Condorcet Maximin Potential (immune to irrelevant garbage candidates)
    M_off = M + torch.eye(k, device=device, dtype=torch.float32) * 1e9
    min_margin = M_off.min(dim=1)[0]
    soft_tie = torch.tanh(M / 10.0).mean(dim=1)
    theta = min_margin + 1e-3 * soft_tie
    winner = int(torch.argmax(theta).item())

    mm_win = float(min_margin[winner].item())
    ident = mm_win / (float(Sx[winner].sum().item() + Sy[winner].sum().item()) + 1.0)

    # Hodge curl residual for diagnostics
    pot = M.mean(dim=1)
    diff_pot = pot.unsqueeze(1) - pot.unsqueeze(0)
    curl_ratio = float((torch.linalg.norm(M - diff_pot) / (torch.linalg.norm(M) + 1e-6)).item())

    return cand[winner], {
        "identifiability": ident,
        "margin": mm_win,
        "curl_ratio": curl_ratio,
        "num_modes": k,
        "theta": theta.detach().cpu().numpy(),
        "candidates": cand,
        "M": M.detach().cpu().numpy(),
        "Sx": Sx.detach().cpu().numpy(),
        "Cx": Cx.detach().cpu().numpy(),
        "Cx_man": Cx_man.detach().cpu().numpy(),
        "Cx_ray": Cx_ray.detach().cpu().numpy(),
        "Sy": Sy.detach().cpu().numpy(),
        "Cy": Cy.detach().cpu().numpy(),
    }
