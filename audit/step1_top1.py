"""Step 1d (plan): Top-1 by static_rarity on identical A / B / AB@20 pools.

 Re-reads point clouds once per fragment, prepares features with the same
 sampling as indoor.prepare (seed 350000 + 1000*si + frag) on GPU when
 available, else CPU (device recorded). Verifies each pool with
 src/registration_v2.py verify() and picks static_rarity. GT/info only score
 after all picks are locked. Empty pool = failure. K=20 (plus K=1/5/10 picks
 from the same verified ordering? No: each K has its own locked index set from
 step1_pool_compare; verify the K=20 pool and report Top-1; oracle@K already
 covers smaller budgets).

 Writes audit/out/step1_top1.json + _pairs.json. Intended for background run.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "audit"))

from get_3dmatch import OUTPUT, SCENES  # noqa: E402
from indoor import TAU, VOXEL, chunks, read_chunk, subsample  # noqa: E402
from indoor_data import labels, read_ply, registration_error  # noqa: E402
from indoor_tables import NAME  # noqa: E402
from src.shortlist import choose  # noqa: E402
from src import registration_v2 as v2  # noqa: E402
from author_control import reference  # noqa: E402
from replay import eth  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def prepare(xyz, seed, frontend, device):
    rng = np.random.default_rng(seed)
    ds = subsample(eth.voxel_downsample(xyz, 0.05)[0], 12000, rng)
    idx = subsample(np.arange(len(ds)), 5000, rng)
    ev = subsample(eth.voxel_downsample(xyz, VOXEL)[0], 3000, rng)
    d = torch.as_tensor(ds, device=device)
    e = torch.as_tensor(ev, device=device)
    n = eth.estimate_normals_gpu(d, radius=0.15, sensor_origin=None, device=device)
    if frontend == "projective":
        f = eth.compute_sign_invariant_fpfh_gpu(d, n, radii=(0.15, 0.30))[idx]
    else:
        ns = eth.estimate_normals_gpu(
            d, radius=0.15, sensor_origin=np.zeros(3, np.float32), device=device)
        f = eth.compute_multiscale_fpfh_gpu(d, ns, idx, radii=(0.15, 0.30), device=device)
    ne = eth.estimate_normals_gpu(d, e, radius=0.15, sensor_origin=None, device=device)
    fe = eth.compute_sign_invariant_fpfh_gpu(e, ne, radii=(0.15, 0.30))
    k, _ = eth.compute_interiority_and_range_map(
        e, ne, ctx_radius=0.45, sensor_origin=None)
    return dict(pts_kp=d[idx], f_kp=f, n_kp_of=n[idx], pts_eval=e,
                n_eval_of=ne, f_eval_si=fe, kappa_int=k)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("frontend", choices=["projective", "signed"])
    p.add_argument("--scene", type=int, default=None,
                   help="only this scene index (for sharding)")
    p.add_argument("--max-pairs", type=int, default=None,
                   help="stop after this many pairs (smoke test)")
    p.add_argument("--out", default="audit/out/step1_top1.json")
    args = p.parse_args()
    t0 = time.monotonic()

    agg = {s: {"n": 0, "top1": {"A": 0, "B": 0, "AB": 0},
              "oracle": {"A": 0, "B": 0, "AB": 0},
              "rescue": 0, "lost": 0, "empty": {"A": 0, "B": 0, "AB": 0}}
           for s in ("match", "low")}
    detail = []
    sis = [args.scene] if args.scene is not None else list(range(len(SCENES)))
    for si in sis:
        scene = SCENES[si]
        _, pairs = labels(scene)
        with ZipFile(OUTPUT / f"{scene}.zip") as z:
            frags = sorted({x for _, keys in chunks(args.frontend, si)
                            for k in keys for x in k})
            scans = {j: prepare(read_ply(z, scene, j), 350000 + 1000 * si + j,
                                args.frontend, DEVICE) for j in frags}
        done = 0
        stop = False
        for path, keys in chunks(args.frontend, si):
            if not path.exists() or stop:
                continue
            recs, _ = read_chunk(path, keys)
            for rec, key in zip(recs, keys):
                if args.max_pairs is not None and done >= args.max_pairs:
                    stop = True
                    break
                i, j = key
                entry = pairs[i, j]
                src, tgt = scans[j], scans[i]
                a = torch.as_tensor(np.asarray(rec["snapped"])[rec["keep"]],
                                    dtype=torch.float32, device=DEVICE)
                b = torch.as_tensor(np.asarray(rec["independent_bank"]),
                                    dtype=torch.float32, device=DEVICE).reshape(-1, 4, 4)
                an = a.cpu().numpy().astype(np.float64)
                bn = b.cpu().numpy().astype(np.float64) if len(b) else bn_empty()
                ab = interleave_np(an, bn)
                pools = {"A": (a, an), "B": (b, bn), "AB": (
                    torch.as_tensor(ab, dtype=torch.float32, device=DEVICE), ab)}
                idx = {}
                for name, (_, pn) in pools.items():
                    idx[name] = choose(pn, np.arange(len(pn)), k=20,
                                       rot=3.0, trans=0.20) if len(pn) else \
                        np.zeros(0, dtype=np.int64)
                picks = {}
                for name, (pt, pn) in pools.items():
                    sel = idx[name]
                    if len(sel) == 0:
                        picks[name] = None
                        continue
                    r = v2.verify(pt[torch.as_tensor(sel, device=DEVICE)],
                                  src, tgt, TAU, VOXEL)
                    picks[name] = int(r["picks"]["static_rarity"])
                for split, info in entry["info"].items():
                    if split not in agg or j - i <= 1:
                        continue
                    info = np.asarray(info, dtype=np.float64)
                    if not info[0, 0] > 0:
                        continue
                    gt = np.asarray(entry["gt"], dtype=np.float64)
                    row = dict(scene=NAME[si], src=j, tgt=i, split=split)
                    for name, (_, pn) in pools.items():
                        sel = idx[name]
                        if len(sel) == 0:
                            agg[split]["empty"][name] += 1
                            row[name] = None
                            continue
                        good = registration_error(pn[sel], gt, info) <= 0.04
                        agg[split]["oracle"][name] += bool(good.any())
                        w = int(picks[name])
                        row[name] = bool(good[w])
                        agg[split]["top1"][name] += bool(good[w])
                    agg[split]["n"] += 1
                    if row["AB"] is True and row["A"] is False:
                        agg[split]["rescue"] += 1
                    if row["A"] is True and row["AB"] is False:
                        agg[split]["lost"] += 1
                    detail.append(row)
                    done += 1
        for v in scans.values():
            for t in v.values():
                del t
        torch.cuda.empty_cache() if DEVICE == "cuda" else None
    out = dict(frontend=args.frontend, device=DEVICE, seconds=round(time.monotonic() - t0, 1),
               groups=agg)
    (ROOT / args.out).write_text(json.dumps(out, indent=1) + "\n")
    suf = args.out.replace(".json", f"_s{args.scene}.json" if args.scene is not None else "_pairs.json")
    (ROOT / suf).write_text(json.dumps(detail) + "\n")
    for s, v in agg.items():
        n = v["n"] or 1
        print(f"[{s}] n={v['n']} " +
              " ".join(f"top1/{k}={val/n:.4f}" for k, val in v["top1"].items()) + " " +
              " ".join(f"or/{k}={val/n:.4f}" for k, val in v["oracle"].items()) +
              f" rescue={v['rescue']} lost={v['lost']} empty={v['empty']} device={DEVICE}")
    print("wrote", args.out)


def bn_empty():
    return np.zeros((0, 4, 4))


def interleave_np(a, b):
    seq_len = max(len(a), len(b))
    parts = []
    for k in range(seq_len):
        if k < len(a):
            parts.append(a[k][None])
        if k < len(b):
            parts.append(b[k][None])
    return np.concatenate(parts, axis=0) if parts else np.zeros((0, 4, 4))


if __name__ == "__main__":
    main()
