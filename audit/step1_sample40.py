"""Step 1b (plan): 40-pair stratified diagnostic sampler.

 From the 107 pairs (A raw+final miss, B hit), stratified-sample 20 by scene
 (largest-remainder proportional, seed 20261214); pair each with the unused
 same-scene both-miss pair of closest symmetric GT-overlap. No reuse.

 Overlap (matching key only, NOT a success criterion): symmetric fraction of
 0.05 m-voxel points with a GT counterpart within 0.10 m, averaged both ways.
 Deterministic: first point per voxel, no RNG.

 Usage: python audit/step1_sample40.py [--seed 20261214]
 Writes audit/out/step1_sample40.json (20 sampled + 20 matched + overlap gaps).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "audit"))

from get_3dmatch import OUTPUT, SCENES  # noqa: E402
from indoor_data import labels, read_ply  # noqa: E402

VOX = 0.05
TAU = 0.10


def voxel_first(xyz, vox):
    q = np.floor(np.asarray(xyz) / vox)
    _, idx = np.unique(q, axis=0, return_index=True)
    return np.asarray(xyz)[np.sort(idx)]


def sym_overlap(xs, xt, gt):
    xs_t = xs @ np.asarray(gt)[:3, :3].T + np.asarray(gt)[:3, 3]
    d1, _ = cKDTree(xt).query(xs_t, k=1)
    d2, _ = cKDTree(xs_t).query(xt, k=1)
    return float(((d1 <= TAU).mean() + (d2 <= TAU).mean()) / 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=20261214)
    args = p.parse_args()

    rows = list(csv.DictReader(open(ROOT / "audit/out/indoor_projective_pairs.csv")))
    low = [r for r in rows if r["split"] == "low" and r["nonadjacent"] == "True"
           and r["valid_info"] == "True"]
    miss107 = [r for r in low if r["success_raw_oracle"] != "1"
               and r["success_oracle"] != "1" and r["independent_valid"] == "True"]
    bothmiss = [r for r in low if r["success_raw_oracle"] != "1"
                and r["success_oracle"] != "1" and r["independent_valid"] != "True"]
    assert len(miss107) == 107, len(miss107)
    assert len(bothmiss) == 523, len(bothmiss)

    by_scene = {}
    for r in miss107:
        by_scene.setdefault(r["scene"], []).append(r)
    # largest-remainder proportional allocation of 20 seats
    total = len(miss107)
    quota = {s: len(v) * 20 / total for s, v in by_scene.items()}
    seats = {s: int(q) for s, q in quota.items()}
    rest = 20 - sum(seats.values())
    for s in sorted(quota, key=lambda s: quota[s] - seats[s], reverse=True)[:rest]:
        seats[s] += 1
    print("seats:", seats, "sum=", sum(seats.values()))
    rng = np.random.default_rng(args.seed)
    sampled = []
    for s in sorted(by_scene):
        cand = sorted(by_scene[s], key=lambda r: (int(r["src"]), int(r["tgt"])))
        assert seats[s] <= len(cand), (s, seats[s], len(cand))
        idx = rng.choice(len(cand), seats[s], replace=False)
        sampled += [cand[k] for k in idx]
    assert len(sampled) == 20

    # overlap cache per (scene, frag)
    clouds = {}

    def cloud(scene_full, frag):
        key = (scene_full, frag)
        if key not in clouds:
            with ZipFile(OUTPUT / f"{scene_full}.zip") as z:
                xyz = read_ply(z, scene_full, frag)
            clouds[key] = voxel_first(xyz, VOX)
        return clouds[key]

    full_of = dict(zip(
        ["kitchen", "home1", "home2", "hotel1", "hotel2", "hotel3", "study", "lab"],
        SCENES))
    gt_of = {}
    for s in {r["scene"] for r in sampled} | {r["scene"] for r in bothmiss}:
        _, pairs = labels(full_of[s])
        for (a, b), e in pairs.items():
            gt_of[(s, a, b)] = np.asarray(e["gt"], dtype=np.float64)

    def overlap(r):
        s = r["scene"]
        xs = cloud(full_of[s], int(r["src"]))
        xt = cloud(full_of[s], int(r["tgt"]))
        return sym_overlap(xs, xt, gt_of[(s, int(r["tgt"]), int(r["src"]))])

    for r in sampled + bothmiss:
        r["_ov"] = overlap(r)
    used = set()
    pairs_out = []
    for r in sorted(sampled, key=lambda r: (r["scene"], int(r["src"]), int(r["tgt"]))):
        cand = [m for m in bothmiss if m["scene"] == r["scene"]
                and (m["scene"], m["src"], m["tgt"]) not in used]
        assert cand, f"no match candidate in {r['scene']}"
        m = min(cand, key=lambda m: (abs(m["_ov"] - r["_ov"]), int(m["src"]), int(m["tgt"])))
        used.add((m["scene"], m["src"], m["tgt"]))
        pairs_out.append(dict(
            scene=r["scene"],
            a_hit=dict(src=int(r["src"]), tgt=int(r["tgt"]), overlap=round(r["_ov"], 4)),
            b_miss=dict(src=int(m["src"]), tgt=int(m["tgt"]), overlap=round(m["_ov"], 4)),
            overlap_gap=round(abs(m["_ov"] - r["_ov"]), 4)))
    out = dict(seed=args.seed, seats=seats, pairs=pairs_out,
               note="A_hit = A raw+final miss but B hit; B_miss = both pools miss, closest overlap, no reuse.")
    (ROOT / "audit/out/step1_sample40.json").write_text(json.dumps(out, indent=1) + "\n")
    gaps = [d["overlap_gap"] for d in pairs_out]
    print(f"wrote 20+20 pairs; overlap gap median={np.median(gaps):.4f} max={max(gaps):.4f}")
    for d in pairs_out:
        print(f"  {d['scene']:8s} hit({d['a_hit']['src']:3d},{d['a_hit']['tgt']:3d}) ov={d['a_hit']['overlap']:.3f} "
              f"miss({d['b_miss']['src']:3d},{d['b_miss']['tgt']:3d}) ov={d['b_miss']['overlap']:.3f}")


if __name__ == "__main__":
    main()
