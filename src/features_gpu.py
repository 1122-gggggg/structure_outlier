import numpy as np
import torch


def voxel_downsample(pts: np.ndarray, voxel_size: float, keep_pts: np.ndarray | None = None):
    """
    Voxel-downsample pts [N, 3] using integer grid hashing.
    If keep_pts [M, 3] is provided, builds support points as:
      keep_pts (first M points, exact coordinates) + voxel centroids of pts not occupying keep_pts voxels,
    or merges them cleanly returning (pts_support [S, 3], kp_indices [M] = np.arange(M)).
    When keep_pts is None, returns (pts_ds [S, 3], unique_idx_first [S]).
    """
    pts = np.asarray(pts, dtype=np.float32)
    coords = np.floor(pts / voxel_size).astype(np.int64)
    # Bit-pack if within safe range [-500000, 500000]
    offset = 1 << 19
    if np.all(coords >= -offset) and np.all(coords < offset):
        keys = (coords[:, 0] + offset) | ((coords[:, 1] + offset) << 20) | ((coords[:, 2] + offset) << 40)
        order = np.argsort(keys, kind="mergesort")
        sorted_keys = keys[order]
        is_new = np.empty(len(sorted_keys), dtype=bool)
        is_new[0] = True
        is_new[1:] = sorted_keys[1:] != sorted_keys[:-1]
        group_starts = np.flatnonzero(is_new)
        # Centroids via add.reduceat
        sorted_pts = pts[order].astype(np.float64)
        sums = np.add.reduceat(sorted_pts, group_starts, axis=0)
        counts = np.diff(np.append(group_starts, len(sorted_pts)))[:, None]
        centroids = (sums / counts).astype(np.float32)
        first_idx = order[group_starts]
    else:
        _, first_idx, inv = np.unique(coords, axis=0, return_index=True, return_inverse=True)
        n_vox = len(first_idx)
        centroids = np.zeros((n_vox, 3), dtype=np.float64)
        np.add.at(centroids, inv, pts.astype(np.float64))
        counts = np.bincount(inv, minlength=n_vox)[:, None]
        centroids = (centroids / counts).astype(np.float32)

    if keep_pts is None:
        return centroids, first_idx

    keep_pts = np.asarray(keep_pts, dtype=np.float32)
    # Keep exact keypoints as indices 0..M-1, plus centroids whose voxels are not already occupied by keep_pts
    keep_coords = np.floor(keep_pts / voxel_size).astype(np.int64)
    cent_coords = np.floor(centroids / voxel_size).astype(np.int64)
    if np.all(keep_coords >= -offset) and np.all(keep_coords < offset) and np.all(cent_coords >= -offset) and np.all(cent_coords < offset):
        keep_keys = (keep_coords[:, 0] + offset) | ((keep_coords[:, 1] + offset) << 20) | ((keep_coords[:, 2] + offset) << 40)
        cent_keys = (cent_coords[:, 0] + offset) | ((cent_coords[:, 1] + offset) << 20) | ((cent_coords[:, 2] + offset) << 40)
        mask_extra = ~np.isin(cent_keys, keep_keys)
    else:
        keep_set = set(map(tuple, keep_coords))
        mask_extra = np.array([tuple(c) not in keep_set for c in cent_coords], dtype=bool)

    pts_support = np.concatenate([keep_pts, centroids[mask_extra]], axis=0)
    kp_indices = np.arange(len(keep_pts), dtype=np.int64)
    return pts_support, kp_indices


@torch.no_grad()
def estimate_normals_gpu(
    pts_support: np.ndarray | torch.Tensor,
    query_pts: np.ndarray | torch.Tensor | None = None,
    radius: float = 0.30,
    max_nn: int = 35,
    min_nn: int = 12,
    sensor_origin: np.ndarray | torch.Tensor | None = None,
    device: str = "cuda",
    chunk_size: int = 1024,
) -> torch.Tensor:
    """
    Estimate PCA surface normals [M, 3] on GPU using hybrid radius + min_nn KNN fallback.
    Returns float32 tensor on `device`.
    """
    if not isinstance(pts_support, torch.Tensor):
        pts_t = torch.from_numpy(np.asarray(pts_support, dtype=np.float32)).to(device)
    else:
        pts_t = pts_support.to(device=device, dtype=torch.float32)

    if query_pts is None:
        q_t = pts_t
    elif not isinstance(query_pts, torch.Tensor):
        q_t = torch.from_numpy(np.asarray(query_pts, dtype=np.float32)).to(device)
    else:
        q_t = query_pts.to(device=device, dtype=torch.float32)

    n_sup = pts_t.shape[0]
    m_q = q_t.shape[0]
    k_eff = min(max_nn, n_sup)
    min_k = min(min_nn, n_sup)
    r2 = float(radius * radius)
    normals = torch.empty((m_q, 3), device=device, dtype=torch.float32)

    pts_norm2 = (pts_t * pts_t).sum(dim=1)  # [N_sup]

    for start in range(0, m_q, chunk_size):
        end = min(start + chunk_size, m_q)
        qc = q_t[start:end]  # [B, 3]
        qc_norm2 = (qc * qc).sum(dim=1, keepdim=True)
        d2 = qc_norm2 + pts_norm2.unsqueeze(0) - 2.0 * (qc @ pts_t.t())
        d2.clamp_(min=0.0)

        top_d2, top_idx = torch.topk(-d2, k=k_eff, dim=1)
        top_d2 = -top_d2  # [B, k_eff], sorted ascending

        # Hybrid mask: within radius OR among closest min_k neighbors
        within_r = top_d2 <= r2
        if min_k > 0:
            within_r[:, :min_k] = True
        mask = within_r.unsqueeze(-1).float()  # [B, k_eff, 1]

        nbrs = pts_t[top_idx]  # [B, k_eff, 3]
        counts = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        mean = (nbrs * mask).sum(dim=1, keepdim=True) / counts
        centered = (nbrs - mean) * mask
        cov = torch.bmm(centered.transpose(1, 2), centered) / counts  # [B, 3, 3]
        # Regularize slightly for numerical safety
        cov = cov + 1e-8 * torch.eye(3, device=device, dtype=torch.float32).unsqueeze(0)
        _, evecs = torch.linalg.eigh(cov)
        n_chunk = evecs[:, :, 0]  # smallest eigenvalue eigenvector

        if sensor_origin is not None:
            if not isinstance(sensor_origin, torch.Tensor):
                orig = torch.tensor(sensor_origin, device=device, dtype=torch.float32).view(1, 3)
            else:
                orig = sensor_origin.to(device=device, dtype=torch.float32).view(1, 3)
            view_dir = orig - qc
            flip = (n_chunk * view_dir).sum(dim=1, keepdim=True) < 0
            n_chunk = torch.where(flip, -n_chunk, n_chunk)
        else:
            # Deterministic outward/upward orientation (downstream origin-free code uses |dot|)
            centroid = pts_t.mean(dim=0, keepdim=True)
            out_dir = qc - centroid
            dot_c = (n_chunk * out_dir).sum(dim=1, keepdim=True)
            flip = torch.where(dot_c.abs() > 1e-3, dot_c < 0, n_chunk[:, 2:3] < 0)
            n_chunk = torch.where(flip, -n_chunk, n_chunk)

        normals[start:end] = torch.nn.functional.normalize(n_chunk, dim=1)

    return normals


@torch.no_grad()
def _compute_spfh_single_scale(
    pts_t: torch.Tensor,
    normals_t: torch.Tensor,
    radius: float,
    max_nn: int = 48,
    min_nn: int = 12,
    bins: int = 11,
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute SPFH [N, 3*bins] for all support points and return neighbor indices/weights for Pass-2 aggregation.
    """
    device = pts_t.device
    n = pts_t.shape[0]
    k_eff = min(max_nn, n)
    min_k = min(min_nn, n)
    r2 = float(radius * radius)
    eps_d = 0.05 * radius

    spfh = torch.zeros((n, 3 * bins), device=device, dtype=torch.float32)
    all_nbr_idx = torch.empty((n, k_eff), device=device, dtype=torch.long)
    all_nbr_w = torch.zeros((n, k_eff), device=device, dtype=torch.float32)

    pts_norm2 = (pts_t * pts_t).sum(dim=1)
    ref_x = torch.tensor([1.0, 0.0, 0.0], device=device, dtype=torch.float32)
    ref_y = torch.tensor([0.0, 1.0, 0.0], device=device, dtype=torch.float32)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        b = end - start
        qc = pts_t[start:end]
        nc = normals_t[start:end]  # [B, 3]
        qc_norm2 = (qc * qc).sum(dim=1, keepdim=True)
        d2 = qc_norm2 + pts_norm2.unsqueeze(0) - 2.0 * (qc @ pts_t.t())
        d2.clamp_(min=0.0)

        top_d2, top_idx = torch.topk(-d2, k=k_eff, dim=1)
        top_d2 = -top_d2
        dist = torch.sqrt(top_d2 + 1e-12)

        valid = top_d2 <= r2
        if min_k > 0:
            valid[:, :min_k] = True
        # Exclude self
        valid = valid & (dist > 1e-6)

        nbr_p = pts_t[top_idx]      # [B, k_eff, 3]
        nbr_n = normals_t[top_idx]  # [B, k_eff, 3]
        delta = nbr_p - qc.unsqueeze(1)
        d_unit = delta / dist.unsqueeze(-1).clamp(min=1e-6)

        u = nc.unsqueeze(1).expand_as(d_unit)  # [B, k_eff, 3]
        v_raw = torch.cross(u, d_unit, dim=-1)
        v_norm = torch.linalg.norm(v_raw, dim=-1, keepdim=True)
        # Fallback perpendicular vector if u // d_unit
        fallback_ref = torch.where(u[..., 0:1].abs() < 0.9, ref_x.view(1, 1, 3), ref_y.view(1, 1, 3))
        v_fb = torch.cross(u, fallback_ref, dim=-1)
        v = torch.where(v_norm > 1e-5, v_raw / v_norm.clamp(min=1e-6), torch.nn.functional.normalize(v_fb, dim=-1))
        w = torch.cross(u, v, dim=-1)

        alpha = (v * nbr_n).sum(dim=-1).clamp(-1.0, 1.0)                 # [-1, 1]
        phi = (u * d_unit).sum(dim=-1).clamp(-1.0, 1.0)                  # [-1, 1]
        theta = torch.atan2((w * nbr_n).sum(dim=-1), (u * nbr_n).sum(dim=-1))  # [-pi, pi]

        # Normalize to [0, bins - 1e-5]
        f1 = ((alpha + 1.0) * 0.5).clamp(0.0, 1.0 - 1e-6) * bins
        f2 = ((phi + 1.0) * 0.5).clamp(0.0, 1.0 - 1e-6) * bins
        f3 = ((theta + np.pi) / (2.0 * np.pi)).clamp(0.0, 1.0 - 1e-6) * bins

        b1 = f1.long().clamp(0, bins - 1)
        b2 = (f2.long() + bins).clamp(bins, 2 * bins - 1)
        b3 = (f3.long() + 2 * bins).clamp(2 * bins, 3 * bins - 1)

        vf = valid.float()
        hist = torch.zeros((b, 3 * bins), device=device, dtype=torch.float32)
        hist.scatter_add_(1, b1, vf)
        hist.scatter_add_(1, b2, vf)
        hist.scatter_add_(1, b3, vf)

        cnt = vf.sum(dim=1, keepdim=True).clamp(min=1.0)
        spfh[start:end] = hist / cnt

        nbr_w = torch.where(valid, 1.0 / dist.clamp(min=eps_d), torch.zeros_like(dist))
        w_sum = nbr_w.sum(dim=1, keepdim=True).clamp(min=1e-6)
        all_nbr_idx[start:end] = top_idx
        all_nbr_w[start:end] = nbr_w / w_sum

    return spfh, all_nbr_idx, all_nbr_w, (all_nbr_w.sum(dim=1) > 0)


@torch.no_grad()
def compute_multiscale_fpfh_gpu(
    pts_support: np.ndarray | torch.Tensor,
    normals_support: torch.Tensor,
    kp_indices: np.ndarray | torch.Tensor,
    radii: tuple[float, ...] = (0.35, 0.75),
    max_nn: int = 48,
    min_nn: int = 12,
    bins: int = 11,
    device: str = "cuda",
) -> torch.Tensor:
    """
    Compute multi-scale L2-normalized FPFH descriptors [M, len(radii)*3*bins] on GPU for kp_indices.
    """
    if not isinstance(pts_support, torch.Tensor):
        pts_t = torch.from_numpy(np.asarray(pts_support, dtype=np.float32)).to(device)
    else:
        pts_t = pts_support.to(device=device, dtype=torch.float32)
    normals_t = normals_support.to(device=device, dtype=torch.float32)
    if not isinstance(kp_indices, torch.Tensor):
        kp_idx_t = torch.from_numpy(np.asarray(kp_indices, dtype=np.int64)).to(device)
    else:
        kp_idx_t = kp_indices.to(device=device, dtype=torch.long)

    feats = []
    for r in radii:
        spfh, nbr_idx, nbr_w, _ = _compute_spfh_single_scale(
            pts_t, normals_t, radius=float(r), max_nn=max_nn, min_nn=min_nn, bins=bins
        )
        kp_nbr_idx = nbr_idx[kp_idx_t]  # [M, k_eff]
        kp_nbr_w = nbr_w[kp_idx_t]      # [M, k_eff]
        # Pass 2: FPFH = SPFH(i) + sum_j w_ij * SPFH(j)
        nbr_spfh = spfh[kp_nbr_idx]     # [M, k_eff, 3*bins]
        agg = (nbr_spfh * kp_nbr_w.unsqueeze(-1)).sum(dim=1)
        fpfh_scale = torch.nn.functional.normalize(spfh[kp_idx_t] + agg, p=2, dim=1)
        feats.append(fpfh_scale)

    fpfh_all = torch.cat(feats, dim=1)
    return torch.nn.functional.normalize(fpfh_all, p=2, dim=1)


@torch.no_grad()
def compute_sign_invariant_fpfh_gpu(
    pts_t: torch.Tensor,
    normals_t: torch.Tensor,
    radii: tuple[float, ...] = (0.35, 0.75),
    max_nn: int = 48,
    min_nn: int = 12,
    bins: int = 11,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """
    Projective RP^2 sign-invariant multi-scale FPFH descriptor [N, len(radii)*3*bins].
    100% invariant to normal sign flips (n -> -n) and full SE(3) rigid transforms.
    """
    device = pts_t.device
    n = pts_t.shape[0]
    k_eff = min(max_nn, n)
    min_k = min(min_nn, n)
    pts_norm2 = (pts_t * pts_t).sum(dim=1)
    feats = []

    for radius in radii:
        r2 = float(radius * radius)
        eps_d = 0.05 * float(radius)
        spfh = torch.zeros((n, 3 * bins), device=device, dtype=torch.float32)
        all_nbr_idx = torch.empty((n, k_eff), device=device, dtype=torch.long)
        all_nbr_w = torch.zeros((n, k_eff), device=device, dtype=torch.float32)

        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            b = end - start
            qc = pts_t[start:end]
            nc = normals_t[start:end]
            qc_norm2 = (qc * qc).sum(dim=1, keepdim=True)
            d2 = (qc_norm2 + pts_norm2.unsqueeze(0) - 2.0 * (qc @ pts_t.t())).clamp(min=0.0)

            top_d2, top_idx = torch.topk(-d2, k=k_eff, dim=1)
            top_d2 = -top_d2
            dist = torch.sqrt(top_d2 + 1e-12)

            valid = top_d2 <= r2
            if min_k > 0:
                valid[:, :min_k] = True
            valid = valid & (dist > 1e-6)

            nbr_p = pts_t[top_idx]
            nbr_n = normals_t[top_idx]
            d_unit = (nbr_p - qc.unsqueeze(1)) / dist.unsqueeze(-1).clamp(min=1e-6)
            ni = nc.unsqueeze(1).expand_as(d_unit)

            f1 = (ni * d_unit).sum(dim=-1).abs().clamp(0.0, 1.0 - 1e-6) * bins
            f2 = (ni * nbr_n).sum(dim=-1).abs().clamp(0.0, 1.0 - 1e-6) * bins
            cr = torch.cross(ni, d_unit, dim=-1)
            cr_n = torch.linalg.norm(cr, dim=-1).clamp(min=1e-6)
            f3 = ((cr * nbr_n).sum(dim=-1).abs() / cr_n).clamp(0.0, 1.0 - 1e-6) * bins

            b1 = f1.long().clamp(0, bins - 1)
            b2 = (f2.long() + bins).clamp(bins, 2 * bins - 1)
            b3 = (f3.long() + 2 * bins).clamp(2 * bins, 3 * bins - 1)

            vf = valid.float()
            hist = torch.zeros((b, 3 * bins), device=device, dtype=torch.float32)
            hist.scatter_add_(1, b1, vf)
            hist.scatter_add_(1, b2, vf)
            hist.scatter_add_(1, b3, vf)
            spfh[start:end] = hist / vf.sum(dim=1, keepdim=True).clamp(min=1.0)

            nw = torch.where(valid, 1.0 / dist.clamp(min=eps_d), torch.zeros_like(dist))
            w_sum = nw.sum(dim=1, keepdim=True).clamp(min=1e-6)
            all_nbr_idx[start:end] = top_idx
            all_nbr_w[start:end] = nw / w_sum

        agg = (spfh[all_nbr_idx] * all_nbr_w.unsqueeze(-1)).sum(dim=1)
        feats.append(torch.nn.functional.normalize(spfh + agg, p=2, dim=1))

    return torch.nn.functional.normalize(torch.cat(feats, dim=1), p=2, dim=1)


@torch.no_grad()
def compute_interiority_and_range_map(
    pts_eval: torch.Tensor,
    normals_eval: torch.Tensor,
    ctx_radius: float = 0.60,
    min_self_dist: float = 0.05,
    sensor_origin: np.ndarray | torch.Tensor | None = None,
    n_az: int = 360,
    n_el: int = 120,
) -> tuple[torch.Tensor, dict | None]:
    """
    Precompute:
      1) Origin-free manifold interiority kappa_int [M] in [0, 1] using 8 tangent-plane azimuth sectors.
      2) Optional spherical range map for c_ray when sensor_origin is provided.
    """
    device = pts_eval.device
    m = pts_eval.shape[0]
    d2 = torch.cdist(pts_eval, pts_eval)
    # Neighbors within ctx_radius and outside min_self_dist
    nbr_mask = (d2 <= ctx_radius) & (d2 >= min_self_dist)  # [M, M]

    # Tangent plane basis (e1, e2) perpendicular to n
    ref_x = torch.tensor([1.0, 0.0, 0.0], device=device, dtype=torch.float32).view(1, 3)
    ref_y = torch.tensor([0.0, 1.0, 0.0], device=device, dtype=torch.float32).view(1, 3)
    ref = torch.where(normals_eval[:, 0:1].abs() < 0.9, ref_x, ref_y)
    e1 = torch.nn.functional.normalize(torch.cross(normals_eval, ref, dim=1), dim=1)  # [M, 3]
    e2 = torch.cross(normals_eval, e1, dim=1)                                         # [M, 3]

    # Compute in chunks to keep peak memory small
    kappa = torch.zeros(m, device=device, dtype=torch.float32)
    chunk = 512
    for s in range(0, m, chunk):
        e = min(s + chunk, m)
        delta = pts_eval.unsqueeze(0) - pts_eval[s:e].unsqueeze(1)  # [B, M, 3]
        dn = (delta * normals_eval[s:e].unsqueeze(1)).sum(dim=-1).abs()
        valid = nbr_mask[s:e] & (dn <= 0.4 * ctx_radius)
        u = (delta * e1[s:e].unsqueeze(1)).sum(dim=-1)
        v = (delta * e2[s:e].unsqueeze(1)).sum(dim=-1)
        ang = torch.atan2(v, u) + np.pi  # [0, 2*pi]
        sector = ((ang / (2.0 * np.pi)) * 8.0).long().clamp(0, 7)
        # Check which of the 8 sectors has at least one valid neighbor
        occ = torch.zeros((e - s, 8), device=device, dtype=torch.bool)
        for sec_id in range(8):
            occ[:, sec_id] = (valid & (sector == sec_id)).any(dim=1)
        kappa[s:e] = occ.float().sum(dim=1) / 8.0

    range_map = None
    if sensor_origin is not None:
        if not isinstance(sensor_origin, torch.Tensor):
            orig = torch.tensor(sensor_origin, device=device, dtype=torch.float32).view(1, 3)
        else:
            orig = sensor_origin.to(device=device, dtype=torch.float32).view(1, 3)
        d = pts_eval - orig
        rng = torch.linalg.norm(d, dim=1)
        valid_r = rng > 1e-3
        d_v = d[valid_r]
        r_v = rng[valid_r]
        az = torch.atan2(d_v[:, 1], d_v[:, 0])  # [-pi, pi]
        el = torch.asin((d_v[:, 2] / r_v).clamp(-1.0, 1.0))  # [-pi/2, pi/2]
        ia = (((az + np.pi) / (2.0 * np.pi)) * n_az).long().clamp(0, n_az - 1)
        ie = (((el + 0.5 * np.pi) / np.pi) * n_el).long().clamp(0, n_el - 1)
        flat_idx = ie * n_az + ia

        inf_val = 1e6
        min_grid = torch.full((n_el * n_az,), inf_val, device=device, dtype=torch.float32)
        min_grid.scatter_reduce_(0, flat_idx, r_v, reduce="amin", include_self=True)
        min_grid_2d = min_grid.view(1, 1, n_el, n_az)
        # 3x3 conservative minimum dilation (circular in azimuth via padding)
        pad_az = torch.cat([min_grid_2d[..., -1:], min_grid_2d, min_grid_2d[..., :1]], dim=-1)
        min_3x3 = -torch.nn.functional.max_pool2d(
            -pad_az, kernel_size=3, stride=1, padding=(1, 0)
        )  # [1, 1, n_el, n_az]
        observed = min_3x3 < (inf_val * 0.5)
        range_map = {
            "origin": orig,
            "min_range_2d": min_3x3.squeeze(0).squeeze(0),  # [n_el, n_az]
            "observed_2d": observed.squeeze(0).squeeze(0),  # [n_el, n_az]
            "n_az": n_az,
            "n_el": n_el,
        }

    return kappa, range_map
