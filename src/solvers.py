import itertools
import numpy as np
import networkx as nx
import torch


@torch.no_grad()
def build_correspondences_gpu(
    pts_x: np.ndarray | torch.Tensor,
    fpfh_x: torch.Tensor,
    pts_y: np.ndarray | torch.Tensor,
    fpfh_y: torch.Tensor,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    For each source keypoint x_i, find its nearest neighbor y_i in FPFH feature space.
    Returns (X [N, 3], Y [N, 3], src_idx [N], tgt_idx [N]) on device.
    """
    if not isinstance(pts_x, torch.Tensor):
        tx = torch.from_numpy(np.asarray(pts_x, dtype=np.float32)).to(device)
    else:
        tx = pts_x.to(device=device, dtype=torch.float32)
    if not isinstance(pts_y, torch.Tensor):
        ty = torch.from_numpy(np.asarray(pts_y, dtype=np.float32)).to(device)
    else:
        ty = pts_y.to(device=device, dtype=torch.float32)

    # FPFH vectors are L2-normalized -> max cosine similarity = min L2 distance
    sim = fpfh_x @ fpfh_y.t()  # [Nx, Ny]
    tgt_idx = sim.argmax(dim=1)
    src_idx = torch.arange(tx.shape[0], device=device, dtype=torch.long)
    return tx, ty[tgt_idx], src_idx, tgt_idx


@torch.no_grad()
def build_correspondences_entropy_topk(
    pts_x: np.ndarray | torch.Tensor,
    fpfh_x: torch.Tensor,
    pts_y: np.ndarray | torch.Tensor,
    fpfh_y: torch.Tensor,
    max_k: int = 4,
    ratio_gate: float = 0.86,
    max_total: int = 5000,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Ratio-Gated Top-k correspondences (legacy function name): keeps Top-1 for every
    source point, plus up to (max_k - 1) additional clones when d_0 / d_k >= ratio_gate.
    Exact descriptor ties are retained rather than assigned a zero ratio.
    """
    if not isinstance(pts_x, torch.Tensor):
        tx = torch.from_numpy(np.asarray(pts_x, dtype=np.float32)).to(device)
    else:
        tx = pts_x.to(device=device, dtype=torch.float32)
    if not isinstance(pts_y, torch.Tensor):
        ty = torch.from_numpy(np.asarray(pts_y, dtype=np.float32)).to(device)
    else:
        ty = pts_y.to(device=device, dtype=torch.float32)

    sim = fpfh_x @ fpfh_y.t()
    d = torch.sqrt((2.0 - 2.0 * sim).clamp(min=0.0))
    k_eff = min(max_k, ty.shape[0])
    top_d, top_j = torch.topk(-d, k=k_eff, dim=1)
    top_d = -top_d

    keep_mask = torch.zeros_like(top_d, dtype=torch.bool)
    keep_mask[:, 0] = True
    if k_eff > 1:
        nearest = top_d[:, 0:1]
        ratio = nearest / top_d.clamp(min=1e-6)
        exact_tie = (nearest <= 1e-6) & (top_d <= 1e-6)
        ratio = torch.where(exact_tie, torch.ones_like(ratio), ratio)
        keep_mask[:, 1:] = ratio[:, 1:] >= ratio_gate

    src_i, rank_k = torch.nonzero(keep_mask, as_tuple=True)
    tgt_i = top_j[src_i, rank_k]
    if src_i.numel() > max_total:
        prio = -top_d[src_i, rank_k] + (rank_k == 0).float() * 10.0
        _, sel = torch.topk(prio, k=max_total)
        src_i, tgt_i = src_i[sel], tgt_i[sel]
    return tx[src_i], ty[tgt_i], src_i, tgt_i


@torch.no_grad()
def build_compatibility_matrices(
    X: torch.Tensor,
    Y: torch.Tensor,
    tau_comp: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute first-order spatial compatibility A and second-order S2 = A * (B @ B^T).
    """
    dx = torch.cdist(X, X)
    dy = torch.cdist(Y, Y)
    diff = dx - dy
    A = torch.clamp(1.0 - (diff * diff) / (tau_comp * tau_comp), min=0.0)
    # Exclude self-edges and degenerate zero-length baselines
    valid_pair = (dx > 1e-4) & (dy > 1e-4)
    A = A * valid_pair.float()
    A.fill_diagonal_(0.0)
    B = (A > 0.0).float()
    S2 = A * torch.mm(B, B.t())
    S2.fill_diagonal_(0.0)
    return A, B, S2


@torch.no_grad()
def weighted_svd(X: torch.Tensor, Y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """
    Batched or single weighted Kabsch SVD solving min sum_i w_i ||R x_i + t - y_i||^2.
    X, Y: [..., K, 3], w: [..., K]
    Returns T: [..., 4, 4]
    """
    squeeze = False
    if X.ndim == 2:
        X = X.unsqueeze(0)
        Y = Y.unsqueeze(0)
        w = w.unsqueeze(0)
        squeeze = True

    B = X.shape[0]
    w_sum = w.sum(dim=1, keepdim=True).clamp(min=1e-8)
    wn = (w / w_sum).unsqueeze(-1)  # [B, K, 1]

    x_mean = (X * wn).sum(dim=1, keepdim=True)
    y_mean = (Y * wn).sum(dim=1, keepdim=True)
    xc = X - x_mean
    yc = Y - y_mean

    H = torch.bmm((xc * wn).transpose(1, 2), yc)  # [B, 3, 3]
    U, _, Vh = torch.linalg.svd(H)
    R = torch.bmm(Vh.transpose(1, 2), U.transpose(1, 2))
    det = torch.linalg.det(R)
    # Fix improper rotations (det < 0)
    flip = (det < 0).view(B, 1, 1)
    if flip.any():
        Vh_fixed = Vh.clone()
        Vh_fixed[:, -1, :] = torch.where(flip.squeeze(-1), -Vh_fixed[:, -1, :], Vh_fixed[:, -1, :])
        R = torch.bmm(Vh_fixed.transpose(1, 2), U.transpose(1, 2))

    t = y_mean.squeeze(1) - torch.bmm(R, x_mean.transpose(1, 2)).squeeze(-1)  # [B, 3]

    T = torch.eye(4, device=X.device, dtype=torch.float32).unsqueeze(0).repeat(B, 1, 1)
    T[:, :3, :3] = R
    T[:, :3, 3] = t
    return T.squeeze(0) if squeeze else T


def pose_error(T_est: np.ndarray | torch.Tensor, T_gt: np.ndarray | torch.Tensor) -> tuple[float, float]:
    """Return (rotation_error_deg, translation_error_m)."""
    if isinstance(T_est, torch.Tensor):
        T_est = T_est.detach().cpu().numpy()
    if isinstance(T_gt, torch.Tensor):
        T_gt = T_gt.detach().cpu().numpy()
    R_err = T_est[:3, :3] @ T_gt[:3, :3].T
    cos_val = np.clip((np.trace(R_err) - 1.0) * 0.5, -1.0, 1.0)
    re_deg = float(np.degrees(np.arccos(cos_val)))
    te_m = float(np.linalg.norm(T_est[:3, 3] - T_gt[:3, 3]))
    return re_deg, te_m


@torch.no_grad()
def se3_nms(
    poses: torch.Tensor,
    scores: torch.Tensor,
    rot_thresh_deg: float = 5.0,
    trans_thresh: float = 0.35,
    top_k: int = 15,
) -> torch.Tensor:
    """
    Greedy SE(3) Non-Maximum Suppression. Returns indices of kept distinct poses (up to top_k).
    """
    if poses.shape[0] == 0:
        return torch.empty(0, device=poses.device, dtype=torch.long)

    order = torch.argsort(scores, descending=True)
    cos_thresh = float(np.cos(np.radians(rot_thresh_deg)))
    t2_thresh = float(trans_thresh * trans_thresh)

    kept = []
    R_all = poses[:, :3, :3]
    t_all = poses[:, :3, 3]
    for idx in order.tolist():
        if not kept:
            kept.append(idx)
        else:
            k_t = torch.tensor(kept, device=poses.device, dtype=torch.long)
            # trace(R_i @ R_k^T) = sum_{a,b} R_i[a,b] * R_k[a,b]
            tr = (R_all[k_t] * R_all[idx].unsqueeze(0)).sum(dim=(1, 2))
            cos_a = (tr - 1.0) * 0.5
            dt2 = ((t_all[k_t] - t_all[idx].unsqueeze(0)) ** 2).sum(dim=1)
            is_dup = ((cos_a >= cos_thresh) & (dt2 <= t2_thresh)).any().item()
            if not is_dup:
                kept.append(idx)
        if len(kept) >= top_k:
            break
    return torch.tensor(kept, device=poses.device, dtype=torch.long)


@torch.no_grad()
def eval_correspondence_score(
    poses: torch.Tensor, X: torch.Tensor, Y: torch.Tensor, inlier_thresh: float, chunk: int = 256
) -> torch.Tensor:
    """
    Compute soft correspondence inlier score sum_i max(0, 1 - r_i^2 / tau^2) for batched poses [M, 4, 4].
    """
    m = poses.shape[0]
    scores = torch.empty(m, device=X.device, dtype=torch.float32)
    tau2 = float(inlier_thresh * inlier_thresh)
    Xt = X.t()  # [3, N]
    for s in range(0, m, chunk):
        e = min(s + chunk, m)
        R = poses[s:e, :3, :3]
        t = poses[s:e, :3, 3:4]
        Xp = (torch.matmul(R, Xt.unsqueeze(0)) + t).transpose(1, 2)  # [B, N, 3]
        r2 = ((Xp - Y.unsqueeze(0)) ** 2).sum(dim=-1)
        scores[s:e] = torch.clamp(1.0 - r2 / tau2, min=0.0).sum(dim=1)
    return scores


@torch.no_grad()
def run_ransac(
    X: torch.Tensor,
    Y: torch.Tensor,
    iters: int = 50000,
    inlier_thresh: float = 0.12,
    seed: int = 42,
) -> torch.Tensor:
    """
    Batched GPU 3-point RANSAC with triangle edge-length pre-filtering and inlier SVD refinement.
    """
    device = X.device
    n = X.shape[0]
    if n < 3:
        return torch.eye(4, device=device, dtype=torch.float32)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    # Sample triplets in chunks
    best_score = -1.0
    best_pose = torch.eye(4, device=device, dtype=torch.float32)
    batch = 5000
    for s in range(0, iters, batch):
        b = min(batch, iters - s)
        idx = torch.randint(0, n, (b, 3), device=device, generator=gen)
        xs = X[idx]  # [B, 3, 3]
        ys = Y[idx]  # [B, 3, 3]

        dx01 = torch.linalg.norm(xs[:, 0] - xs[:, 1], dim=1)
        dx12 = torch.linalg.norm(xs[:, 1] - xs[:, 2], dim=1)
        dx20 = torch.linalg.norm(xs[:, 2] - xs[:, 0], dim=1)
        dy01 = torch.linalg.norm(ys[:, 0] - ys[:, 1], dim=1)
        dy12 = torch.linalg.norm(ys[:, 1] - ys[:, 2], dim=1)
        dy20 = torch.linalg.norm(ys[:, 2] - ys[:, 0], dim=1)

        ok = (
            (torch.abs(dx01 - dy01) < inlier_thresh)
            & (torch.abs(dx12 - dy12) < inlier_thresh)
            & (torch.abs(dx20 - dy20) < inlier_thresh)
            & (dx01 > 0.05) & (dx12 > 0.05) & (dx20 > 0.05)
        )
        if not ok.any():
            continue
        xs_ok = xs[ok]
        ys_ok = ys[ok]
        w_ok = torch.ones((xs_ok.shape[0], 3), device=device, dtype=torch.float32)
        T_cand = weighted_svd(xs_ok, ys_ok, w_ok)

        # Evaluate inlier count in sub-chunks
        for c0 in range(0, T_cand.shape[0], 256):
            c1 = min(c0 + 256, T_cand.shape[0])
            Tc = T_cand[c0:c1]
            Xp = (torch.matmul(Tc[:, :3, :3], X.t().unsqueeze(0)) + Tc[:, :3, 3:4]).transpose(1, 2)
            r2 = ((Xp - Y.unsqueeze(0)) ** 2).sum(dim=-1)
            cnt = (r2 < (inlier_thresh * inlier_thresh)).sum(dim=1).float()
            mx_val, mx_i = torch.max(cnt, dim=0)
            if float(mx_val.item()) > best_score:
                best_score = float(mx_val.item())
                best_pose = Tc[mx_i].clone()

    # Final 1-step inlier refinement
    Xp = (X @ best_pose[:3, :3].t()) + best_pose[:3, 3]
    r2 = ((Xp - Y) ** 2).sum(dim=1)
    w = torch.clamp(1.0 - r2 / (inlier_thresh * inlier_thresh), min=0.0)
    if (w > 0).sum() >= 3:
        best_pose = weighted_svd(X, Y, w)
    return best_pose


@torch.no_grad()
def run_sc2_pcr(
    X: torch.Tensor,
    Y: torch.Tensor,
    A: torch.Tensor,
    S2: torch.Tensor,
    inlier_thresh: float = 0.12,
    num_seeds: int = 200,
    knn_k: int = 30,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    SC2-PCR (Chen et al., CVPR'22): top-K seeds by S2 degree, local spectral leading eigenvector
    on top-30 S2 neighbors, weighted SVD, 1-step global inlier re-estimation.
    Returns (best_pose [4,4], refined_poses [Ks,4,4], refined_scores [Ks]).
    """
    n = X.shape[0]
    k_s = min(num_seeds, n)
    k_n = min(knn_k, n)
    deg = S2.sum(dim=1)
    _, seeds = torch.topk(deg, k=k_s)

    # Include seed itself + top (k_n - 1) neighbors by S2[seed]
    S2_seed = S2[seeds].clone()
    S2_seed[torch.arange(k_s, device=X.device), seeds] = 1e9
    _, nbr_idx = torch.topk(S2_seed, k=k_n, dim=1)  # [Ks, k_n]

    # Gather submatrices S2[nbr_idx, nbr_idx] -> [Ks, k_n, k_n]
    row_idx = nbr_idx.unsqueeze(2).expand(-1, k_n, k_n)
    col_idx = nbr_idx.unsqueeze(1).expand(-1, k_n, k_n)
    S2_sub = S2[row_idx, col_idx]

    # Leading eigenvector via 8 power iterations
    v = torch.ones((k_s, k_n, 1), device=X.device, dtype=torch.float32)
    for _ in range(8):
        v = torch.bmm(S2_sub, v)
        v_norm = torch.linalg.norm(v, dim=1, keepdim=True).clamp(min=1e-8)
        v = v / v_norm
    w_loc = v.squeeze(-1).clamp(min=0.0)
    # Fallback uniform if degenerate
    zero_w = w_loc.sum(dim=1, keepdim=True) < 1e-6
    w_loc = torch.where(zero_w, torch.ones_like(w_loc), w_loc)

    T_init = weighted_svd(X[nbr_idx], Y[nbr_idx], w_loc)  # [Ks, 4, 4]

    # 1-step global inlier re-estimation
    tau2 = float(inlier_thresh * inlier_thresh)
    Xt = X.t().unsqueeze(0)
    Xp = (torch.matmul(T_init[:, :3, :3], Xt) + T_init[:, :3, 3:4]).transpose(1, 2)  # [Ks, N, 3]
    r2 = ((Xp - Y.unsqueeze(0)) ** 2).sum(dim=-1)
    w_glob = torch.clamp(1.0 - r2 / tau2, min=0.0)
    valid_ref = (w_glob > 0).sum(dim=1) >= 3
    w_safe = torch.where(valid_ref.unsqueeze(1), w_glob, torch.ones_like(w_glob))
    T_ref = weighted_svd(
        X.unsqueeze(0).expand(k_s, -1, -1),
        Y.unsqueeze(0).expand(k_s, -1, -1),
        w_safe,
    )
    T_ref = torch.where(valid_ref.view(k_s, 1, 1), T_ref, T_init)

    scores = eval_correspondence_score(T_ref, X, Y, inlier_thresh)
    best_idx = int(torch.argmax(scores).item())
    return T_ref[best_idx], T_ref, scores


@torch.no_grad()
def _rodrigues_batch(omega: torch.Tensor) -> torch.Tensor:
    """Convert [B, 3] axis-angle vectors into [B, 3, 3] rotation matrices."""
    theta = torch.linalg.norm(omega, dim=1, keepdim=True)  # [B, 1]
    small = theta < 1e-6
    axis = omega / theta.clamp(min=1e-6)
    kx, ky, kz = axis[:, 0], axis[:, 1], axis[:, 2]
    z = torch.zeros_like(kx)
    K = torch.stack([
        torch.stack([z, -kz, ky], dim=1),
        torch.stack([kz, z, -kx], dim=1),
        torch.stack([-ky, kx, z], dim=1),
    ], dim=1)  # [B, 3, 3]
    I3 = torch.eye(3, device=omega.device, dtype=torch.float32).unsqueeze(0)
    sin_t = torch.sin(theta).unsqueeze(-1)
    cos_t = torch.cos(theta).unsqueeze(-1)
    R = I3 + sin_t * K + (1.0 - cos_t) * torch.bmm(K, K)
    # First-order approx for tiny angles
    R_small = I3 + K * theta.unsqueeze(-1)
    return torch.where(small.unsqueeze(-1), R_small, R)


@torch.no_grad()
def basin_snap_gpu(
    poses: torch.Tensor,
    X_eval: torch.Tensor,
    nX_eval: torch.Tensor,
    Y_eval: torch.Tensor,
    nY_eval: torch.Tensor,
    tau_d: float,
    iters: int = 6,
) -> torch.Tensor:
    """
    Fast trimmed/Tukey local manifold convergence for K <= 15 hypotheses on GPU.
    Blends 0.7 point-to-plane + 0.3 point-to-point + 1e-3 LM damping.
    """
    k = poses.shape[0]
    if k == 0:
        return poses
    T = poses.clone()
    r_trim = 2.5 * tau_d
    r_trim2 = r_trim * r_trim
    I6 = 1e-3 * torch.eye(6, device=poses.device, dtype=torch.float32)

    for _ in range(iters):
        for idx in range(k):
            R = T[idx, :3, :3]
            t = T[idx, :3, 3]
            p = (X_eval @ R.t()) + t
            dmat = torch.cdist(p, Y_eval)
            min_d, nn_idx = torch.min(dmat, dim=1)
            mask = min_d < r_trim
            if int(mask.sum().item()) < 6:
                continue
            pm = p[mask]
            ym = Y_eval[nn_idx[mask]]
            nym = nY_eval[nn_idx[mask]]
            dm2 = (min_d[mask] ** 2)
            # Tukey biweight
            w = (1.0 - dm2 / r_trim2) ** 2  # [M]

            diff = pm - ym  # [M, 3]
            # Point-to-plane Jacobian row: [ (p x n)^T, n^T ], residual: n^T (p - y)
            pxn = torch.cross(pm, nym, dim=1)  # [M, 3]
            J_pl = torch.cat([pxn, nym], dim=1)  # [M, 6]
            r_pl = (nym * diff).sum(dim=1)       # [M]
            w_pl = (0.7 * w).unsqueeze(1)
            H_pl = J_pl.t() @ (J_pl * w_pl)
            g_pl = J_pl.t() @ (r_pl * (0.7 * w))

            # Point-to-point: d(p)/d(xi) = [ -[p]_x, I3 ]
            M = pm.shape[0]
            px, py, pz = pm[:, 0], pm[:, 1], pm[:, 2]
            z = torch.zeros_like(px)
            skew_p = torch.stack([
                torch.stack([z, -pz, py], dim=1),
                torch.stack([pz, z, -px], dim=1),
                torch.stack([-py, px, z], dim=1),
            ], dim=1)  # [M, 3, 3]
            I3_m = torch.eye(3, device=poses.device, dtype=torch.float32).unsqueeze(0).expand(M, -1, -1)
            J_pt = torch.cat([-skew_p, I3_m], dim=2)  # [M, 3, 6]
            w_pt = (0.3 * w).view(M, 1, 1)
            H_pt = (J_pt.transpose(1, 2) @ (J_pt * w_pt)).sum(dim=0)
            g_pt = (J_pt.transpose(1, 2) @ (diff.unsqueeze(-1) * w_pt)).sum(dim=(0, 2))

            H = H_pl + H_pt + I6
            g = g_pl + g_pt
            xi = -torch.linalg.solve(H, g)  # [6]: [omega, v]
            # Clamp step size for stability
            if torch.linalg.norm(xi[:3]) > 0.35 or torch.linalg.norm(xi[3:]) > 1.0:
                continue
            dR = _rodrigues_batch(xi[:3].unsqueeze(0)).squeeze(0)
            dt = xi[3:]
            T[idx, :3, :3] = dR @ R
            T[idx, :3, 3] = dR @ t + dt
    return T


@torch.no_grad()
def run_sc2_pcr_tcd(
    poses_snapped: torch.Tensor,
    X_eval: torch.Tensor,
    Y_eval: torch.Tensor,
    trunc_dist: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    SC2-PCR++ style selection: Bidirectional Global Truncated Chamfer Distance score.
    """
    k = poses_snapped.shape[0]
    if k == 0:
        return torch.eye(4, device=X_eval.device, dtype=torch.float32), torch.empty(0)
    tau2 = float(trunc_dist * trunc_dist)
    scores = torch.empty(k, device=X_eval.device, dtype=torch.float32)
    for i in range(k):
        R = poses_snapped[i, :3, :3]
        t = poses_snapped[i, :3, 3]
        Xp = (X_eval @ R.t()) + t
        dmat = torch.cdist(Xp, Y_eval)
        d_xy2 = torch.min(dmat, dim=1)[0] ** 2
        d_yx2 = torch.min(dmat, dim=0)[0] ** 2
        scores[i] = (
            torch.clamp(1.0 - d_xy2 / tau2, min=0.0).sum()
            + torch.clamp(1.0 - d_yx2 / tau2, min=0.0).sum()
        )
    best_idx = int(torch.argmax(scores).item())
    return poses_snapped[best_idx], scores


@torch.no_grad()
def run_mac_clique(
    X: torch.Tensor,
    Y: torch.Tensor,
    S2: torch.Tensor,
    inlier_thresh: float = 0.12,
    max_nodes: int = 800,
    max_deg: int = 35,
    max_cliques_eval: int = 300,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    MAC-style Maximal Clique hypothesis generation + consensus selection.
    Uses bounded mutual top-degree subgraph for deterministic fast Bron-Kerbosch enumeration.
    """
    n = X.shape[0]
    deg = S2.sum(dim=1)
    k_nodes = min(max_nodes, n)
    _, top_nodes = torch.topk(deg, k=k_nodes)
    S2_sub = S2[top_nodes][:, top_nodes]

    # Keep top max_deg mutual edges per node
    k_e = min(max_deg, k_nodes)
    vals, nbrs = torch.topk(S2_sub, k=k_e, dim=1)
    adj_dir = torch.zeros_like(S2_sub, dtype=torch.bool)
    row_i = torch.arange(k_nodes, device=X.device).unsqueeze(1).expand(-1, k_e)
    adj_dir[row_i, nbrs] = vals > 0.0
    adj_sym = (adj_dir & adj_dir.t()).cpu().numpy()

    G = nx.from_numpy_array(adj_sym)
    G.remove_edges_from(nx.selfloop_edges(G))
    S2_np = S2_sub.cpu().numpy()

    cliques = []
    for clq in itertools.islice(nx.find_cliques(G), 5000):
        if len(clq) >= 3:
            sub = S2_np[np.ix_(clq, clq)]
            cliques.append((float(sub.sum()), clq))
    if not cliques:
        # Fallback to top-1 SC2-like star if graph disconnected
        T_eye = torch.eye(4, device=X.device, dtype=torch.float32)
        return T_eye, T_eye.unsqueeze(0), torch.zeros(1, device=X.device)

    cliques.sort(key=lambda x: x[0], reverse=True)
    cliques = cliques[:max_cliques_eval]

    poses = []
    top_nodes_np = top_nodes.cpu().numpy()
    for _, clq in cliques:
        orig_idx = torch.from_numpy(top_nodes_np[np.array(clq, dtype=np.int64)]).to(X.device)
        w_clq = S2[orig_idx][:, orig_idx].sum(dim=1).clamp(min=1e-6)
        poses.append(weighted_svd(X[orig_idx], Y[orig_idx], w_clq))
    T_clq = torch.stack(poses, dim=0)  # [C, 4, 4]

    scores = eval_correspondence_score(T_clq, X, Y, inlier_thresh)
    best_idx = int(torch.argmax(scores).item())
    return T_clq[best_idx], T_clq, scores


@torch.no_grad()
def run_mhopreg_rank(
    candidates: torch.Tensor,
    X: torch.Tensor,
    Y: torch.Tensor,
    inlier_thresh: float = 0.12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    MHopReg-style Distribution-Aware Ranking:
      score = (Inlier Score) * (det(Cov(inliers) + 0.01 I_3))^(1/6).
    """
    k = candidates.shape[0]
    if k == 0:
        return torch.eye(4, device=X.device, dtype=torch.float32), torch.empty(0)
    tau2 = float(inlier_thresh * inlier_thresh)
    I3 = 0.01 * torch.eye(3, device=X.device, dtype=torch.float32)

    scores = torch.empty(k, device=X.device, dtype=torch.float32)
    Xt = X.t().unsqueeze(0)
    for s in range(0, k, 128):
        e = min(s + 128, k)
        Tc = candidates[s:e]
        Xp = (torch.matmul(Tc[:, :3, :3], Xt) + Tc[:, :3, 3:4]).transpose(1, 2)
        r2 = ((Xp - Y.unsqueeze(0)) ** 2).sum(dim=-1)
        w = torch.clamp(1.0 - r2 / tau2, min=0.0)  # [B, N]
        inl_score = w.sum(dim=1)
        for j in range(e - s):
            mask = r2[j] < tau2
            if int(mask.sum().item()) < 4:
                cov_det = 1e-6
            else:
                xm = X[mask]
                xc = xm - xm.mean(dim=0, keepdim=True)
                cov = (xc.t() @ xc) / float(xm.shape[0]) + I3
                cov_det = float(torch.linalg.det(cov).clamp(min=1e-12).item()) ** (1.0 / 6.0)
            scores[s + j] = inl_score[j] * cov_det

    best_idx = int(torch.argmax(scores).item())
    return candidates[best_idx], scores
