import json
import os
import sys
import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.features_gpu import (
    voxel_downsample,
    estimate_normals_gpu,
    compute_multiscale_fpfh_gpu,
    compute_sign_invariant_fpfh_gpu,
    compute_interiority_and_range_map,
)
from src.solvers import (
    build_correspondences_gpu,
    build_correspondences_entropy_topk,
    build_compatibility_matrices,
    pose_error,
    se3_nms,
    run_ransac,
    run_sc2_pcr,
    basin_snap_gpu,
    run_sc2_pcr_tcd,
    run_mac_clique,
    run_mhopreg_rank,
)
from src.doppelgangers_3d import extract_submodular_modes, hodgerank_verify


def random_se3(rng: np.random.Generator, trans_range: float = 15.0) -> np.ndarray:
    A = rng.standard_normal((3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Q
    T[:3, 3] = rng.uniform(-trans_range, trans_range, size=3)
    return T


def _sample_box_surface(rng, x0, x1, y0, y1, z0, z1, n_pts):
    """Sample points uniformly on the 6 faces of an axis-aligned box."""
    lx, ly, lz = x1 - x0, y1 - y0, z1 - z0
    areas = np.array([ly * lz, ly * lz, lx * lz, lx * lz, lx * ly, lx * ly])
    probs = areas / areas.sum()
    faces = rng.choice(6, size=n_pts, p=probs)
    pts = np.empty((n_pts, 3), dtype=np.float32)
    u = rng.uniform(0.0, 1.0, size=n_pts)
    v = rng.uniform(0.0, 1.0, size=n_pts)
    for f_id in range(6):
        m = faces == f_id
        k = int(m.sum())
        if k == 0:
            continue
        if f_id == 0:
            pts[m] = np.stack([np.full(k, x0), y0 + u[m] * ly, z0 + v[m] * lz], axis=1)
        elif f_id == 1:
            pts[m] = np.stack([np.full(k, x1), y0 + u[m] * ly, z0 + v[m] * lz], axis=1)
        elif f_id == 2:
            pts[m] = np.stack([x0 + u[m] * lx, np.full(k, y0), z0 + v[m] * lz], axis=1)
        elif f_id == 3:
            pts[m] = np.stack([x0 + u[m] * lx, np.full(k, y1), z0 + v[m] * lz], axis=1)
        elif f_id == 4:
            pts[m] = np.stack([x0 + u[m] * lx, y0 + v[m] * ly, np.full(k, z0)], axis=1)
        else:
            pts[m] = np.stack([x0 + u[m] * lx, y0 + v[m] * ly, np.full(k, z1)], axis=1)
    return pts


def _make_railing_module(rng, x_offset: float, n_scale: float = 1.0) -> np.ndarray:
    """One 2.0m periodic railing/colonnade bay with distinct 3D post + rails + brace."""
    pts = [
        _sample_box_surface(rng, x_offset - 0.12, x_offset + 0.12, -0.12, 0.12, 0.0, 1.8, int(90 * n_scale)),
        _sample_box_surface(rng, x_offset, x_offset + 2.0, -0.06, 0.06, 1.45, 1.58, int(75 * n_scale)),
        _sample_box_surface(rng, x_offset, x_offset + 2.0, -0.05, 0.05, 0.75, 0.85, int(65 * n_scale)),
    ]
    # Diagonal cross brace
    t = rng.uniform(0.0, 1.0, size=int(50 * n_scale))
    bx = x_offset + 0.12 + t * 1.76
    bz = 0.15 + t * 1.25
    by = rng.uniform(-0.04, 0.04, size=len(t))
    pts.append(np.stack([bx, by, bz], axis=1).astype(np.float32))
    return np.concatenate(pts, axis=0)


def _make_unique_anchor(rng, cx: float, cy: float, n_pts: int = 110) -> np.ndarray:
    """Asymmetric L-shaped hydrant/control pedestal breaking periodic shift symmetry."""
    p1 = _sample_box_surface(rng, cx - 0.28, cx + 0.28, cy - 0.28, cy + 0.28, 0.0, 1.05, int(0.65 * n_pts))
    p2 = _sample_box_surface(rng, cx + 0.10, cx + 0.65, cy - 0.20, cy + 0.20, 0.0, 0.55, int(0.35 * n_pts))
    return np.concatenate([p1, p2], axis=0)


def generate_scenario_a(rng: np.random.Generator, m: int, noise_std: float = 0.015):
    """
    Scenario A: Periodic-Colonnade-FoV-Trap.
    Source X observes modules 0..m-1 + unique anchor near module k=1.
    Target Y observes modules 1..m (Sliding FoV trap: false shift +2.0m matches m bays vs m-1 bays!)
    with +15% density bias on shifted target bays.
    """
    period = 2.0
    x_parts = [_make_railing_module(rng, k * period, n_scale=1.0) for k in range(m)]
    # Ground plane under X: [-0.5, m*period] x [-2.2, 2.2]
    n_gnd_x = int(m * 160)
    gx = rng.uniform(-0.4, m * period + 0.2, size=n_gnd_x)
    gy = rng.uniform(-2.2, 2.2, size=n_gnd_x)
    gz = np.zeros(n_gnd_x, dtype=np.float32)
    x_parts.append(np.stack([gx, gy, gz], axis=1).astype(np.float32))
    # Unique anchor near k=1 (x=2.6, y=-1.1) -> present in BOTH X and Y under true pose,
    # falls onto flat ground under false shift!
    x_parts.append(_make_unique_anchor(rng, cx=2.6, cy=-1.1, n_pts=110))
    pts_x = np.concatenate(x_parts, axis=0)

    # Target Y in canonical world coords: modules 1..m (15% higher density), ground [period-0.2, (m+1)*period+0.4]
    y_parts = [_make_railing_module(rng, k * period, n_scale=1.15) for k in range(1, m + 1)]
    n_gnd_y = int(m * 175)
    gy_x = rng.uniform(period - 0.2, (m + 1) * period + 0.4, size=n_gnd_y)
    gy_y = rng.uniform(-2.2, 2.2, size=n_gnd_y)
    gy_z = np.zeros(n_gnd_y, dtype=np.float32)
    y_parts.append(np.stack([gy_x, gy_y, gy_z], axis=1).astype(np.float32))
    y_parts.append(_make_unique_anchor(rng, cx=2.6, cy=-1.1, n_pts=110))
    pts_y_world = np.concatenate(y_parts, axis=0)

    # Sensor viewpoints in world frame (for realistic FPFH front-end normals; withheld from Origin-Free solver)
    orig_x = np.array([0.5 * m * period, -6.0, 1.8], dtype=np.float32)
    orig_y_world = np.array([0.5 * (m + 1) * period, -6.5, 1.8], dtype=np.float32)

    pts_x = pts_x + rng.normal(0.0, noise_std, size=pts_x.shape).astype(np.float32)
    pts_y_world = pts_y_world + rng.normal(0.0, noise_std, size=pts_y_world.shape).astype(np.float32)

    T_gt = random_se3(rng, trans_range=15.0)
    R_gt = T_gt[:3, :3].astype(np.float32)
    t_gt = T_gt[:3, 3].astype(np.float32)
    pts_y = (pts_y_world @ R_gt.T) + t_gt
    orig_y = (orig_y_world @ R_gt.T) + t_gt
    return pts_x, pts_y, T_gt, orig_x, orig_y


def _make_tower(rng, cx: float, cy: float, n_scale: float = 1.0) -> np.ndarray:
    """Macro 3D lattice tower (1.5m x 1.5m x 4.0m) with full 3D spatial spread."""
    parts = [
        _sample_box_surface(rng, cx - 0.65, cx - 0.45, cy - 0.65, cy - 0.45, 0.0, 4.0, int(65 * n_scale)),
        _sample_box_surface(rng, cx + 0.45, cx + 0.65, cy - 0.65, cy - 0.45, 0.0, 4.0, int(65 * n_scale)),
        _sample_box_surface(rng, cx - 0.65, cx - 0.45, cy + 0.45, cy + 0.65, 0.0, 4.0, int(65 * n_scale)),
        _sample_box_surface(rng, cx + 0.45, cx + 0.65, cy + 0.45, cy + 0.65, 0.0, 4.0, int(65 * n_scale)),
        _sample_box_surface(rng, cx - 0.85, cx + 0.85, cy - 0.15, cy + 0.15, 2.5, 2.75, int(60 * n_scale)),
        _sample_box_surface(rng, cx - 0.55, cx + 0.55, cy - 0.55, cy + 0.55, 3.8, 4.05, int(60 * n_scale)),
    ]
    # Ground patch around tower
    ng = int(120 * n_scale)
    gx = rng.uniform(cx - 2.5, cx + 2.5, size=ng)
    gy = rng.uniform(cy - 2.5, cy + 2.5, size=ng)
    parts.append(np.stack([gx, gy, np.zeros(ng, dtype=np.float32)], axis=1))
    return np.concatenate(parts, axis=0)


def generate_scenario_b(rng: np.random.Generator, m: int, noise_std: float = 0.015):
    """
    Scenario B: Macro-3D-Tower-Clones.
    X observes tower #0 + distant asymmetric control box (at dx=3.5m, dy=-1.5m).
    Y observes m identical clone towers (spacing 7m); tower #0 has the control box,
    while clone towers #1..m-1 have +20% density bias (winning Inlier Count, TCD, and Cov-weighted MHopReg!).
    """
    x_parts = [_make_tower(rng, 0.0, 0.0, n_scale=1.0), _make_unique_anchor(rng, 3.5, -1.5, n_pts=110)]
    # Ground patch under anchor in X
    gx = rng.uniform(1.5, 5.5, size=80)
    gy = rng.uniform(-3.0, 0.5, size=80)
    x_parts.append(np.stack([gx, gy, np.zeros(80, dtype=np.float32)], axis=1))
    pts_x = np.concatenate(x_parts, axis=0)

    y_parts = [_make_tower(rng, 0.0, 0.0, n_scale=1.0), _make_unique_anchor(rng, 3.5, -1.5, n_pts=110)]
    y_parts.append(np.stack([gx, gy, np.zeros(80, dtype=np.float32)], axis=1))
    for k in range(1, m):
        cx = (k % 4) * 7.5
        cy = (k // 4) * 7.5 + (7.5 if k < 4 else 0.0)
        y_parts.append(_make_tower(rng, cx, cy, n_scale=1.20))
        # Flat ground patch where anchor would land under false clone alignment -> interior contradiction!
        gx_c = rng.uniform(cx + 1.5, cx + 5.5, size=90)
        gy_c = rng.uniform(cy - 3.0, cy + 0.5, size=90)
        y_parts.append(np.stack([gx_c, gy_c, np.zeros(90, dtype=np.float32)], axis=1))
    pts_y_world = np.concatenate(y_parts, axis=0)

    orig_x = np.array([-4.0, -5.0, 2.5], dtype=np.float32)
    orig_y_world = np.array([-3.0, -6.5, 2.5], dtype=np.float32)

    pts_x = pts_x + rng.normal(0.0, noise_std, size=pts_x.shape).astype(np.float32)
    pts_y_world = pts_y_world + rng.normal(0.0, noise_std, size=pts_y_world.shape).astype(np.float32)

    T_gt = random_se3(rng, trans_range=15.0)
    R_gt = T_gt[:3, :3].astype(np.float32)
    t_gt = T_gt[:3, 3].astype(np.float32)
    pts_y = (pts_y_world @ R_gt.T) + t_gt
    orig_y = (orig_y_world @ R_gt.T) + t_gt
    return pts_x, pts_y, T_gt, orig_x, orig_y


def run_trial(pts_x, pts_y, T_gt, orig_x, orig_y, device="cuda"):
    voxel_size = 0.08
    v_eval = 0.12
    tau_comp = 0.14
    tau_d = 0.14

    px_ds, _ = voxel_downsample(pts_x, voxel_size)
    py_ds, _ = voxel_downsample(pts_y, voxel_size)
    px_eval_np, _ = voxel_downsample(pts_x, v_eval)
    py_eval_np, _ = voxel_downsample(pts_y, v_eval)
    if len(px_eval_np) > 4000:
        px_eval_np = px_eval_np[np.linspace(0, len(px_eval_np) - 1, 4000, dtype=int)]
    if len(py_eval_np) > 4000:
        py_eval_np = py_eval_np[np.linspace(0, len(py_eval_np) - 1, 4000, dtype=int)]

    # Shared front-end FPFH using scan viewpoint normals
    nx_fpfh = estimate_normals_gpu(px_ds, radius=0.35, sensor_origin=orig_x, device=device)
    ny_fpfh = estimate_normals_gpu(py_ds, radius=0.35, sensor_origin=orig_y, device=device)

    idx_x = np.linspace(0, len(px_ds) - 1, min(len(px_ds), 2500), dtype=int)
    idx_y = np.linspace(0, len(py_ds) - 1, min(len(py_ds), 4500), dtype=int)
    fx = compute_multiscale_fpfh_gpu(px_ds, nx_fpfh, idx_x, radii=(0.35, 0.75), device=device)
    fy = compute_multiscale_fpfh_gpu(py_ds, ny_fpfh, idx_y, radii=(0.35, 0.75), device=device)

    # Origin-free normals & sign-invariant FPFH for Stage-2 eval clouds (sensor_origin=None!)
    px_eval_t = torch.from_numpy(px_eval_np).to(device)
    py_eval_t = torch.from_numpy(py_eval_np).to(device)
    nx_eval = estimate_normals_gpu(px_ds, px_eval_t, radius=0.35, sensor_origin=None, device=device)
    ny_eval = estimate_normals_gpu(py_ds, py_eval_t, radius=0.35, sensor_origin=None, device=device)
    fx_eval = compute_sign_invariant_fpfh_gpu(px_eval_t, nx_eval, radii=(0.35, 0.75))
    fy_eval = compute_sign_invariant_fpfh_gpu(py_eval_t, ny_eval, radii=(0.35, 0.75))

    X, Y, src_i, tgt_i = build_correspondences_gpu(px_ds[idx_x], fx, py_ds[idx_y], fy, device=device)
    A, B, S2 = build_compatibility_matrices(X, Y, tau_comp=tau_comp)

    # Baselines (all on identical Top-1 correspondences)
    T_ransac = run_ransac(X, Y, iters=20000, inlier_thresh=tau_comp)
    T_sc2, T_sc2_ref, sc2_scores = run_sc2_pcr(X, Y, A, S2, inlier_thresh=tau_comp)

    keep_sc2 = se3_nms(T_sc2_ref, sc2_scores, rot_thresh_deg=5.0, trans_thresh=0.35, top_k=15)
    sc2_snapped = basin_snap_gpu(T_sc2_ref[keep_sc2], px_eval_t, nx_eval, py_eval_t, ny_eval, tau_d=tau_d, iters=6)
    T_sc2_tcd, _ = run_sc2_pcr_tcd(sc2_snapped, px_eval_t, py_eval_t, trunc_dist=tau_d)

    T_mac, T_mac_all, mac_scores = run_mac_clique(X, Y, S2, inlier_thresh=tau_comp)
    T_mhop, _ = run_mhopreg_rank(torch.cat([T_sc2_ref, T_mac_all], dim=0), X, Y, inlier_thresh=tau_comp)

    # Ours (Origin-Free, Top-1): Stage 1 + Stage 2 on identical Top-1 correspondences
    nx_kp_of = estimate_normals_gpu(px_ds, X, radius=0.35, sensor_origin=None, device=device)
    ny_kp_of = estimate_normals_gpu(py_ds, Y, radius=0.35, sensor_origin=None, device=device)
    modes, sub_scores, info = extract_submodular_modes(
        X, Y, fx, nx_kp_of, fy[tgt_i], ny_kp_of, A, B, S2,
        inlier_thresh=tau_comp, top_k_modes=20,
    )

    kappa_x, _ = compute_interiority_and_range_map(px_eval_t, nx_eval, ctx_radius=0.60, sensor_origin=None)
    kappa_y, _ = compute_interiority_and_range_map(py_eval_t, ny_eval, ctx_radius=0.60, sensor_origin=None)

    T_ours_top1, diag = hodgerank_verify(
        modes, px_eval_t, nx_eval, fx_eval, kappa_x,
        py_eval_t, ny_eval, fy_eval, kappa_y,
        tau_d=tau_d, v_eval=v_eval, sigma_f=None,
        range_map_X=None, range_map_Y=None, do_basin_snap=True, pre_scores=sub_scores,
    )

    # Ours + Stage-0 (Origin-Free, Top-k): resolves Top-1 starvation under extreme m=12 clones
    Xk, Yk, sk_i, tk_i = build_correspondences_entropy_topk(
        px_ds[idx_x], fx, py_ds[idx_y], fy, max_k=4, ratio_gate=0.86, max_total=5000, device=device
    )
    Ak, Bk, S2k = build_compatibility_matrices(Xk, Yk, tau_comp=tau_comp)
    nx_k_of = estimate_normals_gpu(px_ds, Xk, radius=0.35, sensor_origin=None, device=device)
    ny_k_of = estimate_normals_gpu(py_ds, Yk, radius=0.35, sensor_origin=None, device=device)
    modes_k, sub_scores_k, _ = extract_submodular_modes(
        Xk, Yk, fx[sk_i], nx_k_of, fy[tk_i], ny_k_of, Ak, Bk, S2k,
        inlier_thresh=tau_comp, top_k_modes=20,
    )
    T_ours_topk, diag_k = hodgerank_verify(
        modes_k, px_eval_t, nx_eval, fx_eval, kappa_x,
        py_eval_t, ny_eval, fy_eval, kappa_y,
        tau_d=tau_d, v_eval=v_eval, sigma_f=None,
        range_map_X=None, range_map_Y=None, do_basin_snap=True, pre_scores=sub_scores_k,
    )

    def ok(T):
        re, te = pose_error(T, T_gt)
        return (re < 5.0) and (te < 0.25)

    oracle_ok = any(ok(diag["candidates"][k]) for k in range(diag["candidates"].shape[0]))
    return {
        "RANSAC": ok(T_ransac),
        "SC2-PCR": ok(T_sc2),
        "SC2-PCR++ (Global TCD)": ok(T_sc2_tcd),
        "MAC-Clique": ok(T_mac),
        "MHopReg-Rank": ok(T_mhop),
        "Ours (Origin-Free, Top-1)": ok(T_ours_top1),
        "Ours+Stage0 (Origin-Free, Top-k)": ok(T_ours_topk),
        "Oracle@20 (Top-1 Submod)": oracle_ok,
    }


def main():
    os.makedirs("results", exist_ok=True)
    rng = np.random.default_rng(2026)
    multiplicities = [2, 4, 6, 8, 12]
    n_trials = 20
    methods = [
        "RANSAC",
        "SC2-PCR",
        "SC2-PCR++ (Global TCD)",
        "MAC-Clique",
        "MHopReg-Rank",
        "Ours (Origin-Free, Top-1)",
        "Ours+Stage0 (Origin-Free, Top-k)",
        "Oracle@20 (Top-1 Submod)",
    ]

    summary = {}
    t0 = time.time()
    for scen_name, gen_fn in [
        ("ScenarioA_Periodic_Colonnade_FoV_Trap", generate_scenario_a),
        ("ScenarioB_Macro_3D_Tower_Clones", generate_scenario_b),
    ]:
        summary[scen_name] = {}
        print(f"\n=== {scen_name} ===")
        for m in multiplicities:
            counts = {k: 0 for k in methods}
            for tr in range(n_trials):
                px, py, T_gt, ox, oy = gen_fn(rng, m)
                res = run_trial(px, py, T_gt, ox, oy, device="cuda")
                for k in methods:
                    counts[k] += int(res[k])
            rates = {k: round(100.0 * counts[k] / n_trials, 1) for k in methods}
            summary[scen_name][str(m)] = rates
            print(f"  m={m:2d}: " + " | ".join(f"{k}={rates[k]:5.1f}%" for k in methods))

    with open("results/synthetic_phase_transition.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Plot phase transition curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    styles = {
        "RANSAC": ("#888888", "--", "o"),
        "SC2-PCR": ("#1f77b4", "-.", "s"),
        "SC2-PCR++ (Global TCD)": ("#ff7f0e", "-.", "^"),
        "MAC-Clique": ("#9467bd", ":", "D"),
        "MHopReg-Rank": ("#8c564b", ":", "v"),
        "Ours (Origin-Free, Top-1)": ("#d62728", "-", "*"),
        "Ours+Stage0 (Origin-Free, Top-k)": ("#e377c2", "-", "X"),
        "Oracle@20 (Top-1 Submod)": ("#2ca02c", "--", "P"),
    }
    titles = [
        ("ScenarioA_Periodic_Colonnade_FoV_Trap", "Scenario A: Periodic Colonnade (Sliding-FoV Trap)"),
        ("ScenarioB_Macro_3D_Tower_Clones", "Scenario B: Macro 3D Tower Clones (+20% Bias)"),
    ]
    for ax, (key, title) in zip(axes, titles):
        for meth in methods:
            c, ls, mk = styles[meth]
            ys = [summary[key][str(m)][meth] for m in multiplicities]
            lw = 2.6 if "Ours" in meth else 1.8
            ms = 9 if "Ours" in meth else 6
            ax.plot(multiplicities, ys, color=c, linestyle=ls, marker=mk, linewidth=lw, markersize=ms, label=meth)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Repetition Multiplicity (m)", fontsize=10)
        ax.set_xticks(multiplicities)
        ax.set_ylim(-5, 105)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Registration Recall (%)", fontsize=10)
    axes[1].legend(loc="lower left", fontsize=8.5, framealpha=0.92)
    plt.tight_layout()
    plt.savefig("results/synthetic_phase_transition.png", dpi=180)
    print(f"\nSaved results/synthetic_phase_transition.json and .png in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
