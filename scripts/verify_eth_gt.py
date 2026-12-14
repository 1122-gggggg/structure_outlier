import os
import sys
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.io_eth import read_ply_xyz, read_gt_log, read_keypoints

SCENES = ["gazebo_summer", "gazebo_winter", "wood_autmn", "wood_summer"]


def main():
    eth_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "ETH"))
    total_pairs = 0
    for sc in SCENES:
        sc_dir = os.path.join(eth_root, sc)
        pairs = read_gt_log(os.path.join(sc_dir, "gt.log"))
        total_pairs += len(pairs)
        # Validate all PLYs and keypoints in scene
        plys = sorted(f for f in os.listdir(sc_dir) if f.endswith(".ply"))
        for pf in plys:
            pts = read_ply_xyz(os.path.join(sc_dir, pf))
            kp_file = os.path.join(sc_dir, "01_Keypoints", pf.replace(".ply", "_Keypoints.txt"))
            kp = read_keypoints(kp_file)
            assert pts.ndim == 2 and pts.shape[1] == 3 and len(pts) > 1000, f"Bad PLY {pf}"
            assert np.isfinite(pts).all(), f"NaN/Inf in {pf}"
            assert kp.max() < len(pts) and kp.min() >= 0, f"Keypoint OOB in {pf}"

        # Check pair (0, 1) or first pair
        p0 = pairs[0]
        src = read_ply_xyz(os.path.join(sc_dir, f"Hokuyo_{p0['src_id']}.ply"))
        tgt = read_ply_xyz(os.path.join(sc_dir, f"Hokuyo_{p0['tgt_id']}.ply"))
        T = p0["T_gt"]
        src_tf = (src[::10] @ T[:3, :3].T) + T[:3, 3]
        tree = cKDTree(tgt)
        dists, _ = tree.query(src_tf)
        med = float(np.median(dists))
        status = "PASS" if med < 0.10 else "FAIL"
        print(f"[{status}] {sc:14s} | scans={len(plys)} | pairs={len(pairs):3d} | pair({p0['src_id']}->{p0['tgt_id']}) median_nn={med:.4f}m")
        assert med < 0.10, f"Alignment check failed on {sc}: median_nn={med}"

    print(f"ALL CHECKS PASS: {total_pairs} total gt.log pairs across {len(SCENES)} scenes.")


if __name__ == "__main__":
    main()
