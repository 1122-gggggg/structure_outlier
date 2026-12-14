import json
import os
import sys
import time
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.io_eth import read_ply_xyz, read_gt_log, read_keypoints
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

SCENES = ["gazebo_summer", "gazebo_winter", "wood_autmn", "wood_summer"]
FOREST_SCENES = {"wood_autmn", "wood_summer"}

METHODS = [
    "RANSAC-50K",
    "SC2-PCR",
    "SC2-PCR++ (Global TCD)",
    "MAC-Clique",
    "MHopReg-Rank",
    "Stage-1 Only (Submod+TCD)",
    "Stage-2 Only (SC2+CondorcetGP)",
    "Ours (Origin-Free)",
    "Ours-Ray (Origin-Aware)",
    "Ours+Stage0 (Origin-Free, Top-k)",
    "Oracle@20 (Top-1 Submod)",
]


@torch.no_grad()
def precompute_scene_scans(sc_dir: str, device: str = "cuda") -> dict[int, dict]:
    plys = sorted(f for f in os.listdir(sc_dir) if f.startswith("Hokuyo_") and f.endswith(".ply"))
    cache = {}
    origin = np.array([0.0, 0.0, 0.0], dtype=np.float32)

    for pf in plys:
        sid = int(pf.replace("Hokuyo_", "").replace(".ply", ""))
        pts = read_ply_xyz(os.path.join(sc_dir, pf))
        kp_idx = read_keypoints(os.path.join(sc_dir, "01_Keypoints", f"Hokuyo_{sid}_Keypoints.txt"))
        pts_kp = pts[kp_idx]

        # Support cloud preserves exact 5,000 keypoints at indices 0..4999
        pts_sup, kp_local = voxel_downsample(pts, 0.075, keep_pts=pts_kp)
        pts_sup_t = torch.from_numpy(pts_sup).to(device)
        pts_kp_t = pts_sup_t[: len(pts_kp)]

        # Shared front-end FPFH (Hokuyo local origin (0,0,0) -> consistent normals)
        n_sup_sensor = estimate_normals_gpu(pts_sup_t, radius=0.25, sensor_origin=origin, device=device)
        f_kp = compute_multiscale_fpfh_gpu(pts_sup_t, n_sup_sensor, kp_local, radii=(0.35, 0.75), device=device)

        # Origin-free keypoint normals for Stage 1
        n_kp_of = estimate_normals_gpu(pts_sup_t, pts_kp_t, radius=0.25, sensor_origin=None, device=device)

        # Eval cloud (v_eval = 0.12, capped at 3000)
        pts_eval_np, _ = voxel_downsample(pts, 0.12)
        if len(pts_eval_np) > 3000:
            pts_eval_np = pts_eval_np[np.linspace(0, len(pts_eval_np) - 1, 3000, dtype=int)]
        pts_eval_t = torch.from_numpy(pts_eval_np).to(device)
        n_eval_of = estimate_normals_gpu(pts_sup_t, pts_eval_t, radius=0.30, sensor_origin=None, device=device)
        f_eval_si = compute_sign_invariant_fpfh_gpu(pts_eval_t, n_eval_of, radii=(0.35, 0.75))
        kappa_int, range_map = compute_interiority_and_range_map(
            pts_eval_t, n_eval_of, ctx_radius=0.72, sensor_origin=origin
        )

        cache[sid] = {
            "pts_kp": pts_kp_t,
            "f_kp": f_kp,
            "n_kp_of": n_kp_of,
            "pts_eval": pts_eval_t,
            "n_eval_of": n_eval_of,
            "f_eval_si": f_eval_si,
            "kappa_int": kappa_int,
            "range_map": range_map,
        }
    return cache


def sync_time():
    torch.cuda.synchronize()
    return time.perf_counter()


def evaluate_pair(src: dict, tgt: dict, T_gt: np.ndarray, device: str = "cuda") -> dict:
    tau_comp = 0.12
    tau_d = 0.12
    v_eval = 0.12

    # Shared Top-1 FPFH correspondences (5,000 pairs)
    X, Y, src_i, tgt_i = build_correspondences_gpu(
        src["pts_kp"], src["f_kp"], tgt["pts_kp"], tgt["f_kp"], device=device
    )
    fX = src["f_kp"]
    nX_of = src["n_kp_of"]
    fY = tgt["f_kp"][tgt_i]
    nY_of = tgt["n_kp_of"][tgt_i]
    A, B, S2 = build_compatibility_matrices(X, Y, tau_comp=tau_comp)

    timings = {}
    poses = {}

    # 1. RANSAC-50K
    t0 = sync_time()
    poses["RANSAC-50K"] = run_ransac(X, Y, iters=50000, inlier_thresh=tau_comp)
    timings["RANSAC-50K"] = (sync_time() - t0) * 1000.0

    # 2. SC2-PCR
    t0 = sync_time()
    T_sc2, T_sc2_ref, sc2_scores = run_sc2_pcr(X, Y, A, S2, inlier_thresh=tau_comp)
    t_sc2 = (sync_time() - t0) * 1000.0
    poses["SC2-PCR"] = T_sc2
    timings["SC2-PCR"] = t_sc2

    # Unsupervised aliasing ratio rho_alias from top-2 distinct SC2 modes (separated by >10 deg or >0.5 m)
    keep_alias = se3_nms(T_sc2_ref, sc2_scores, rot_thresh_deg=10.0, trans_thresh=0.50, top_k=2)
    if keep_alias.numel() >= 2:
        rho_alias = float((sc2_scores[keep_alias[1]] / (sc2_scores[keep_alias[0]] + 1e-6)).item())
    else:
        rho_alias = 0.0

    # 3. SC2-PCR++ (Global TCD)
    t0 = sync_time()
    keep_sc2 = se3_nms(T_sc2_ref, sc2_scores, rot_thresh_deg=5.0, trans_thresh=0.35, top_k=15)
    sc2_snapped = basin_snap_gpu(
        T_sc2_ref[keep_sc2], src["pts_eval"], src["n_eval_of"], tgt["pts_eval"], tgt["n_eval_of"], tau_d=tau_d, iters=6
    )
    T_sc2_tcd, _ = run_sc2_pcr_tcd(sc2_snapped, src["pts_eval"], tgt["pts_eval"], trunc_dist=tau_d)
    poses["SC2-PCR++ (Global TCD)"] = T_sc2_tcd
    timings["SC2-PCR++ (Global TCD)"] = t_sc2 + (sync_time() - t0) * 1000.0

    # 4. MAC-Clique
    t0 = sync_time()
    T_mac, T_mac_all, _ = run_mac_clique(X, Y, S2, inlier_thresh=tau_comp)
    t_mac = (sync_time() - t0) * 1000.0
    poses["MAC-Clique"] = T_mac
    timings["MAC-Clique"] = t_mac

    # 5. MHopReg-Rank
    t0 = sync_time()
    T_mhop, _ = run_mhopreg_rank(torch.cat([T_sc2_ref, T_mac_all], dim=0), X, Y, inlier_thresh=tau_comp)
    poses["MHopReg-Rank"] = T_mhop
    timings["MHopReg-Rank"] = t_sc2 + (sync_time() - t0) * 1000.0

    # Stage 1: Submodular GP Log-Det Mode Extraction
    t0 = sync_time()
    modes, sub_scores, info = extract_submodular_modes(
        X, Y, fX, nX_of, fY, nY_of, A, B, S2, inlier_thresh=tau_comp, top_k_modes=20
    )
    t_s1 = (sync_time() - t0) * 1000.0

    # 6. Ablation: Stage-1 Only (Submod + Global TCD)
    t0 = sync_time()
    s1_snapped = basin_snap_gpu(
        modes, src["pts_eval"], src["n_eval_of"], tgt["pts_eval"], tgt["n_eval_of"], tau_d=tau_d, iters=6
    )
    keep_s1 = se3_nms(s1_snapped, sub_scores, rot_thresh_deg=3.0, trans_thresh=0.20, top_k=16)
    s1_snapped_nms = s1_snapped[keep_s1]
    T_s1_tcd, _ = run_sc2_pcr_tcd(s1_snapped_nms, src["pts_eval"], tgt["pts_eval"], trunc_dist=tau_d)
    poses["Stage-1 Only (Submod+TCD)"] = T_s1_tcd
    timings["Stage-1 Only (Submod+TCD)"] = t_s1 + (sync_time() - t0) * 1000.0

    # 7. Ablation: Stage-2 Only (SC2 Top-K + Condorcet-GP)
    t0 = sync_time()
    T_s2_only, _ = hodgerank_verify(
        sc2_snapped, src["pts_eval"], src["n_eval_of"], src["f_eval_si"], src["kappa_int"],
        tgt["pts_eval"], tgt["n_eval_of"], tgt["f_eval_si"], tgt["kappa_int"],
        tau_d=tau_d, v_eval=v_eval, do_basin_snap=False,
    )
    poses["Stage-2 Only (SC2+CondorcetGP)"] = T_s2_only
    timings["Stage-2 Only (SC2+CondorcetGP)"] = t_sc2 + (sync_time() - t0) * 1000.0

    # 8. Ours (Origin-Free) — primary apples-to-apples method (reuses s1_snapped_nms timing cleanly)
    t0 = sync_time()
    T_ours_of, diag_of = hodgerank_verify(
        modes, src["pts_eval"], src["n_eval_of"], src["f_eval_si"], src["kappa_int"],
        tgt["pts_eval"], tgt["n_eval_of"], tgt["f_eval_si"], tgt["kappa_int"],
        tau_d=tau_d, v_eval=v_eval, do_basin_snap=True, pre_scores=sub_scores,
    )
    poses["Ours (Origin-Free)"] = T_ours_of
    timings["Ours (Origin-Free)"] = t_s1 + (sync_time() - t0) * 1000.0

    # 9. Ours-Ray (Origin-Aware)
    t0 = sync_time()
    T_ours_ray, _ = hodgerank_verify(
        modes, src["pts_eval"], src["n_eval_of"], src["f_eval_si"], src["kappa_int"],
        tgt["pts_eval"], tgt["n_eval_of"], tgt["f_eval_si"], tgt["kappa_int"],
        tau_d=tau_d, v_eval=v_eval,
        range_map_X=src["range_map"], range_map_Y=tgt["range_map"],
        do_basin_snap=True, pre_scores=sub_scores,
    )
    poses["Ours-Ray (Origin-Aware)"] = T_ours_ray
    timings["Ours-Ray (Origin-Aware)"] = t_s1 + (sync_time() - t0) * 1000.0

    # 10. Ours + Stage-0 (Origin-Free, Top-k)
    t0 = sync_time()
    Xk, Yk, sk_i, tk_i = build_correspondences_entropy_topk(
        src["pts_kp"], src["f_kp"], tgt["pts_kp"], tgt["f_kp"],
        max_k=3, ratio_gate=0.88, max_total=6000, device=device,
    )
    Ak, Bk, S2k = build_compatibility_matrices(Xk, Yk, tau_comp=tau_comp)
    modes_k, sub_scores_k, _ = extract_submodular_modes(
        Xk, Yk, src["f_kp"][sk_i], src["n_kp_of"][sk_i],
        tgt["f_kp"][tk_i], tgt["n_kp_of"][tk_i], Ak, Bk, S2k,
        inlier_thresh=tau_comp, top_k_modes=20,
    )
    T_ours_topk, _ = hodgerank_verify(
        modes_k, src["pts_eval"], src["n_eval_of"], src["f_eval_si"], src["kappa_int"],
        tgt["pts_eval"], tgt["n_eval_of"], tgt["f_eval_si"], tgt["kappa_int"],
        tau_d=tau_d, v_eval=v_eval, do_basin_snap=True, pre_scores=sub_scores_k,
    )
    poses["Ours+Stage0 (Origin-Free, Top-k)"] = T_ours_topk
    timings["Ours+Stage0 (Origin-Free, Top-k)"] = (sync_time() - t0) * 1000.0

    # Metrics (Official ETH threshold: RE < 15.0 deg AND TE < 0.30 m)
    res = {"rho_alias": rho_alias, "ident": float(diag_of["identifiability"]), "methods": {}}
    for mname, T_est in poses.items():
        re, te = pose_error(T_est, T_gt)
        res["methods"][mname] = {
            "ok": bool(re < 15.0 and te < 0.30),
            "re": re,
            "te": te,
            "time_ms": timings[mname],
        }

    # Oracle@20 (Top-1 Submod)
    oracle_ok = False
    best_re, best_te = 180.0, 999.0
    cands = diag_of["candidates"]
    for c in range(cands.shape[0]):
        re, te = pose_error(cands[c], T_gt)
        if re < 15.0 and te < 0.30:
            oracle_ok = True
        if (re + te * 10.0) < (best_re + best_te * 10.0):
            best_re, best_te = re, te
    res["methods"]["Oracle@20 (Top-1 Submod)"] = {
        "ok": oracle_ok,
        "re": best_re,
        "te": best_te,
        "time_ms": timings["Ours (Origin-Free)"],
    }
    return res


def main():
    os.makedirs("results", exist_ok=True)
    eth_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "ETH"))

    all_records = []
    t_start = time.time()
    for sc in SCENES:
        sc_dir = os.path.join(eth_root, sc)
        print(f"\nPrecomputing scans for {sc} ...")
        scans = precompute_scene_scans(sc_dir, device="cuda")
        pairs = read_gt_log(os.path.join(sc_dir, "gt.log"))
        print(f"Evaluating {len(pairs)} pairs for {sc} ...")
        for p_idx, pair in enumerate(pairs):
            rec = evaluate_pair(scans[pair["src_id"]], scans[pair["tgt_id"]], pair["T_gt"], device="cuda")
            rec["scene"] = sc
            rec["src_id"] = pair["src_id"]
            rec["tgt_id"] = pair["tgt_id"]
            all_records.append(rec)
            if (p_idx + 1) % 50 == 0 or (p_idx + 1) == len(pairs):
                rr_sc2 = 100.0 * np.mean([r["methods"]["SC2-PCR"]["ok"] for r in all_records if r["scene"] == sc])
                rr_ours = 100.0 * np.mean([r["methods"]["Ours (Origin-Free)"]["ok"] for r in all_records if r["scene"] == sc])
                print(f"  [{sc}] {p_idx+1:3d}/{len(pairs)} | SC2-PCR={rr_sc2:5.1f}% | Ours(OF)={rr_ours:5.1f}%")
        del scans
        torch.cuda.empty_cache()

    # Aggregate statistics
    n_total = len(all_records)
    sorted_by_alias = sorted(all_records, key=lambda r: r["rho_alias"], reverse=True)
    n_alias = max(1, n_total // 4)  # Top-25% = 178 pairs
    alias_subset = sorted_by_alias[:n_alias]
    alias_thresh = alias_subset[-1]["rho_alias"]
    forest_subset = [r for r in all_records if r["scene"] in FOREST_SCENES]

    y_true_ident = [1 if r["methods"]["Ours (Origin-Free)"]["ok"] else 0 for r in all_records]
    y_score_ident = [r["ident"] for r in all_records]
    ident_auroc = float(roc_auc_score(y_true_ident, y_score_ident)) if len(set(y_true_ident)) > 1 else 1.0

    def calc_rr(recs, m):
        return round(100.0 * float(np.mean([r["methods"][m]["ok"] for r in recs])), 2)

    def calc_ms(recs, m):
        return round(float(np.mean([r["methods"][m]["time_ms"] for r in recs])), 1)

    table = {}
    for m in METHODS:
        row = {sc: calc_rr([r for r in all_records if r["scene"] == sc], m) for sc in SCENES}
        row["Forest_240"] = calc_rr(forest_subset, m)
        row["HighAlias_Top25"] = calc_rr(alias_subset, m)
        row["Overall_713"] = calc_rr(all_records, m)
        row["Mean_ms"] = calc_ms(all_records, m)
        table[m] = row

    out_data = {
        "n_total": n_total,
        "n_alias_top25": n_alias,
        "alias_rho_threshold": round(alias_thresh, 4),
        "identifiability_auroc": round(ident_auroc, 4),
        "elapsed_s": round(time.time() - t_start, 1),
        "table": table,
        "records": all_records,
    }
    with open("results/eth_results.json", "w") as f:
        json.dump(out_data, f, indent=2)

    # Print summary table
    print("\n=== ETH 713-Pair Benchmark Results (RR % | RE < 15 deg & TE < 0.30 m) ===")
    hdr = f"{'Method':34s} | {'gaz_sum':7s} | {'gaz_win':7s} | {'wood_au':7s} | {'wood_su':7s} | {'Forest':7s} | {'HiAlias':7s} | {'All_713':7s} | {'ms':6s}"
    print(hdr)
    print("-" * len(hdr))
    for m in METHODS:
        r = table[m]
        print(
            f"{m:34s} | {r['gazebo_summer']:6.2f}% | {r['gazebo_winter']:6.2f}% | "
            f"{r['wood_autmn']:6.2f}% | {r['wood_summer']:6.2f}% | {r['Forest_240']:6.2f}% | "
            f"{r['HighAlias_Top25']:6.2f}% | {r['Overall_713']:6.2f}% | {r['Mean_ms']:6.1f}"
        )
    print(f"\nTop-25% High-Aliasing threshold rho_alias >= {alias_thresh:.3f} (N={n_alias})")
    print(f"Identifiability Certificate AUROC (Ours Origin-Free): {ident_auroc:.4f}")

    # Plot ETH comparison bar chart
    fig, ax = plt.subplots(figsize=(11, 5.5))
    plot_methods = [
        "RANSAC-50K", "SC2-PCR", "SC2-PCR++ (Global TCD)", "MAC-Clique",
        "MHopReg-Rank", "Ours (Origin-Free)", "Ours-Ray (Origin-Aware)", "Ours+Stage0 (Origin-Free, Top-k)"
    ]
    x = np.arange(len(plot_methods))
    w = 0.26
    ax.bar(x - w, [table[m]["Overall_713"] for m in plot_methods], width=w, label="Overall (713 pairs)", color="#4c72b0")
    ax.bar(x, [table[m]["Forest_240"] for m in plot_methods], width=w, label="Pure Forest (240 pairs)", color="#55a868")
    ax.bar(x + w, [table[m]["HighAlias_Top25"] for m in plot_methods], width=w, label="High-Aliasing Top-25% (178 pairs)", color="#c44e52")
    ax.set_xticks(x)
    ax.set_xticklabels(plot_methods, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylabel("Registration Recall (%)", fontsize=10)
    ax.set_ylim(0, 105)
    ax.set_title("ETH TLS Benchmark (713 Pairs): Overall vs. Pure Forest vs. High-Aliasing Subset", fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/eth_comparison.png", dpi=180)


if __name__ == "__main__":
    main()
