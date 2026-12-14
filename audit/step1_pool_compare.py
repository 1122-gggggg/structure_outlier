"""Step 1 (plan): A / B / AB-interleaved oracle comparison at fixed budgets.

 Compares, per pair, three post-refinement pools with identical dedup:
  A  = rec["snapped"][rec["keep"]]            (own refined shortlist)
  B  = rec["independent_bank"]                (author SC2 order, jointly refined)
  AB = interleave A1,B1,A2,B2... then choose() to K (plan: rot=3.0, trans=0.20)

 Dedup calls src/shortlist.py choose() (post-refinement NMS, same as refine's
 thresholds). Oracle uses indoor_data.registration_error <= 0.04 per split info.
 No scores cross pools; no point clouds needed (poses + GT + info only).
 Empty pool counts as failure; short pools are kept as-is (no duplication).

 Usage: python audit/step1_pool_compare.py projective [--out audit/out/step1_pool_compare.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "audit"))

from get_3dmatch import SCENES  # noqa: E402
from indoor import chunks, read_chunk  # noqa: E402
from indoor_data import labels, registration_error  # noqa: E402
from indoor_tables import NAME  # noqa: E402
from src.shortlist import choose  # noqa: E402

KS = (1, 5, 10, 20)
ROT, TRANS = 3.0, 0.20


def as_poses(arr):
    t = np.broadcast_to(np.eye(4), (len(arr), 4, 4)).copy()
    t[:, :3, :] = np.asarray(arr, dtype=np.float64)[:, :12].reshape(-1, 3, 4)
    return t


def to_bank(rec_list):
    """Stack snapped[keep] as (N,3,4) float64; B may be empty."""
    out = []
    for rec in rec_list:
        out.append(np.asarray(rec["snapped"], dtype=np.float64)[rec["keep"]])
    return out


def interleave(a, b):
    seq = []
    for k in range(max(len(a), len(b))):
        if k < len(a):
            seq.append(("a", k))
        if k < len(b):
            seq.append(("b", k))
    if len(a) + len(b) == 0:
        return np.zeros((0, 4, 4)), []
    poses = np.concatenate(
        [a[k][None] if tag == "a" else b[k][None] for tag, k in seq], axis=0
    )
    return poses, seq


def topk(poses, k):
    if len(poses) == 0 or k < 1:
        return np.zeros((0,), dtype=np.int64)
    order = np.arange(len(poses))
    return choose(poses, order, k=k, rot=ROT, trans=TRANS)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("frontend", choices=["projective", "signed"])
    p.add_argument("--out", default="audit/out/step1_pool_compare.json")
    args = p.parse_args()

    rows = {k: {"n": 0, "oracle": {f"A@{k}": 0 for k in KS} | {f"B@{k}": 0 for k in KS} | {f"AB@{k}": 0 for k in KS},
                "rescue_AB_vs_A": 0, "lost_AB_vs_A": 0,
                "rescue_AB_vs_B": 0, "lost_AB_vs_B": 0,
                "rescue_B_vs_A": 0, "lost_B_vs_A": 0} for k in ("match", "low")}
    detail = []
    for si, scene in enumerate(SCENES):
        try:
            _, pairs = labels(scene)
        except FileNotFoundError as e:
            print(f"missing data for {scene}: {e}", flush=True)
            continue
        for path, keys in chunks(args.frontend, si):
            if not path.exists():
                print(f"missing {path}", flush=True)
                continue
            recs, _ = read_chunk(path, keys)
            for rec, key in zip(recs, keys):
                i, j = key
                entry = pairs[i, j]
                assert rec["pair"] == [i, j]
                a = np.asarray(rec["snapped"], dtype=np.float64)[rec["keep"]]
                b = np.asarray(rec["independent_bank"], dtype=np.float64).reshape(-1, 4, 4)
                ab_poses, _ = interleave(a, b)
                pools = {"A": a, "B": b, "AB": ab_poses}
                # lock indices per pool first (CPU), then score
                idx = {name: {k: topk(pp, k) for k in KS} for name, pp in pools.items()}
                for split, info in entry["info"].items():
                    if split not in rows:
                        continue
                    info = np.asarray(info, dtype=np.float64)
                    if not (info[0, 0] > 0):
                        continue  # invalid info excluded (spec)
                    if not (j - i > 1):
                        continue  # main table: nonadjacent only
                    gt = np.asarray(entry["gt"], dtype=np.float64)
                    ok = {}
                    for name, pp in pools.items():
                        ok[name] = {}
                        if len(pp):
                            good = registration_error(pp, gt, info) <= 0.04
                        else:
                            good = np.zeros(0, dtype=bool)
                        for k in KS:
                            sel = idx[name][k]
                            ok[name][k] = bool(good[sel].any()) if len(sel) else False
                    for name in pools:
                        for k in KS:
                            rows[split]["oracle"][f"{name}@{k}"] += ok[name][k]
                    rows[split]["n"] += 1
                    k = 20
                    if ok["AB"][k] and not ok["A"][k]:
                        rows[split]["rescue_AB_vs_A"] += 1
                    if ok["A"][k] and not ok["AB"][k]:
                        rows[split]["lost_AB_vs_A"] += 1
                    if ok["AB"][k] and not ok["B"][k]:
                        rows[split]["rescue_AB_vs_B"] += 1
                    if ok["B"][k] and not ok["AB"][k]:
                        rows[split]["lost_AB_vs_B"] += 1
                    if ok["B"][k] and not ok["A"][k]:
                        rows[split]["rescue_B_vs_A"] += 1
                    if ok["A"][k] and not ok["B"][k]:
                        rows[split]["lost_B_vs_A"] += 1
                    detail.append(dict(scene=scene, src=j, tgt=i, split=split,
                                       **{f"{n}@{k}": ok[n][k] for n in pools for k in KS}))
    out = dict(frontend=args.frontend, K=list(KS), rot=ROT, trans=TRANS,
               groups={s: dict(n=v["n"], oracle=v["oracle"],
                               rescue_AB_vs_A=v["rescue_AB_vs_A"], lost_AB_vs_A=v["lost_AB_vs_A"],
                               rescue_AB_vs_B=v["rescue_AB_vs_B"], lost_AB_vs_B=v["lost_AB_vs_B"],
                               rescue_B_vs_A=v["rescue_B_vs_A"], lost_B_vs_A=v["lost_B_vs_A"]) for s, v in rows.items()})
    for s, v in rows.items():
        n = v["n"]
        print(f"[{s}] n={n}")
        for k in KS:
            a = v["oracle"][f"A@{k}"] / n if n else float("nan")
            b = v["oracle"][f"B@{k}"] / n if n else float("nan")
            ab = v["oracle"][f"AB@{k}"] / n if n else float("nan")
            print(f"  K={k:2d} A={a:.4f} B={b:.4f} AB={ab:.4f}")
        print(f"  ABvsA rescue={v['rescue_AB_vs_A']} lost={v['lost_AB_vs_A']} | "
              f"ABvsB rescue={v['rescue_AB_vs_B']} lost={v['lost_AB_vs_B']} | "
              f"BvsA rescue={v['rescue_B_vs_A']} lost={v['lost_B_vs_A']}")
    (ROOT / args.out).write_text(json.dumps(out, indent=1) + "\n")
    (ROOT / args.out.replace(".json", "_pairs.json")).write_text(json.dumps(detail) + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
