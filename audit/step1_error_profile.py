"""Step 1c (plan): quantitative error profile for the 20 sampled A-miss/B-hit pairs.

 For each pair: A static_rarity winner vs GT (re/te), vs nearest B pose;
 winner TCD/support vs GT TCD/support. Distinguishes discrete far jumps with
 strong support ("wrong by one entity") from low-support garbage, before any
 human looks at overlays. Poses + GT only; no clouds, no scores cross pools.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "audit"))

from alias_check import transform_errors  # noqa: E402
from get_3dmatch import SCENES  # noqa: E402
from indoor import chunks, read_chunk  # noqa: E402
from indoor_data import labels  # noqa: E402

sample = json.loads((ROOT / "audit/out/step1_sample40.json").read_text())
want = {(d["scene"], d["a_hit"]["src"], d["a_hit"]["tgt"]): d for d in sample["pairs"]}
shorts = ["kitchen", "home1", "home2", "hotel1", "hotel2", "hotel3", "study", "lab"]

print(f"{'scene':8s} {'src':>3s} {'tgt':>3s} {'w_re':>7s} {'w_te':>6s} "
      f"{'w_tcd':>8s} {'w_sup':>5s} {'gt_tcd':>8s} {'gt_sup':>6s} {'nearB_re':>8s} {'nearB_te':>8s}")
n_far_strong = 0
for si, scene in enumerate(SCENES):
    short = shorts[si]
    _, pairs = labels(scene)
    for path, keys in chunks("projective", si):
        recs, _ = read_chunk(path, keys)
        for rec, key in zip(recs, keys):
            i, j = key
            if (short, j, i) not in want:
                continue
            a = np.asarray(rec["snapped"], dtype=np.float64)[rec["keep"]]
            b = np.asarray(rec["independent_bank"], dtype=np.float64).reshape(-1, 4, 4)
            wi = rec["picks"]["static_rarity"]
            w = a[wi]
            gt = np.asarray(pairs[i, j]["gt"], dtype=np.float64)
            re, te = transform_errors(w[None], gt)
            # nearest B pose to the A-winner (rotation angle + translation)
            dR = b[:, :3, :3] @ w[:3, :3].T
            cosang = np.clip((np.trace(dR, axis1=1, axis2=2) - 1) / 2, -1, 1)
            ang = np.degrees(np.arccos(cosang))
            dt = np.linalg.norm(b[:, :3, 3] - w[:3, 3], axis=1)
            combo = np.hypot(ang / 3.0, dt / 0.20)
            nb = int(np.argmin(combo))
            sc = rec["scores"]
            wt, ws = sc["tcd"][wi], sc["support"][wi]
            dg = rec["diagnostic"]
            gt_tcd, gt_hits = float(dg["tcd"][0]), int(dg["supported"][0])
            print(f"{short:8s} {j:3d} {i:3d} {re[0]:7.2f} {te[0]:6.3f} "
                  f"{wt:8.1f} {ws:5.0f} {gt_tcd:8.1f} {gt_hits:6d} "
                  f"{ang[nb]:8.2f} {dt[nb]:8.3f}")
            if ((re[0] >= 15 or te[0] >= 0.30) and ws >= 0.5 * gt_hits):
                n_far_strong += 1
print(f"\nfar-from-GT (>=15deg or >=0.30m) with winner support >= 0.5x GT: "
      f"{n_far_strong}/20")
