"""Trace ETH Day-1 pools. Separate refinement, duplicate removal and truncation.

The only input to the selector is the input point clouds and the proposal pool.
The GT and the archived estimates are fetched for comparisons after inference.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

from replay import ROOT, OUT, eth, dg, sol, as_list
from src import registration_v2 as v2
from summarize import ok, read_rows
from check_original import write_json, paired


def host_nms(poses, score, budget=20):
    """Same thresholds and descending priority. Float64 geometry for the controls."""
    p = np.asarray(poses, dtype=np.float64)
    order = np.argsort(-score, kind="stable")
    out = []
    while len(order) and len(out) < budget:
        idx = order[0]
        out.append(int(idx))
        order = order[1:]
        r = (p[order, :3, :3] * p[idx, :3, :3]).sum((1, 2))
        t2 = ((p[order, :3, 3] - p[idx, :3, 3]) ** 2).sum(1)
        order = order[(r < 1 + 2 * np.cos(np.deg2rad(5))) | (t2 > 0.35**2)]
    return np.array(out, dtype=np.int64)


@torch.no_grad()
def evaluate(src, tgt, seed, many, extra_draws):
    trace = []

    def capture(poses, values, *args, **kwargs):
        indices = sol.se3_nms(poses, values, *args, **kwargs)
        trace.append((poses, values, indices))
        return indices

    torch.manual_seed(seed)
    for n in extra_draws:
        torch.randperm(n, device=src["pts_kp"].device)
    args = src["pts_kp"], src["f_kp"], tgt["pts_kp"], tgt["f_kp"]
    if many:
        x, y, s, t = sol.build_correspondences_entropy_topk(
            *args, max_k=3, ratio_gate=0.88, max_total=6000
        )
    else:
        x, y, s, t = sol.build_correspondences_gpu(*args)
    a, b, s2 = sol.build_compatibility_matrices(x, y, 0.12)
    with patch.object(dg, "se3_nms", capture):
        modes, values, _ = dg.extract_submodular_modes(
            x,
            y,
            src["f_kp"][s],
            src["n_kp_of"][s],
            tgt["f_kp"][t],
            tgt["n_kp_of"][t],
            a,
            b,
            s2,
            inlier_thresh=0.12,
            top_k_modes=20,
        )
    raw, logdet, keep0 = trace[0]
    assert len(raw) == 400 and torch.equal(raw[keep0], modes)
    soft = sol.eval_correspondence_score(raw, x, y, 0.12)
    snap, keep = v2.refine(modes, values, src, tgt, 0.12)
    final = snap[keep]
    result = v2.verify(final, src, tgt, 0.12, 0.12)
    # Compute matched alternative proposals without changing the input, seeds,
    # 400 transforms, pose budget or snap iterations.
    raw_np = raw.cpu().numpy()
    soft_np = soft.cpu().numpy()
    ld_np = logdet.cpu().numpy()
    groups = dict(logdet=keep0.cpu().numpy(), soft=host_nms(raw_np, soft_np))
    for lab, start, end in (
        ("spectral", 0, 200),
        ("greedy", 200, 400),
        ("degree", 0, 120),
        ("rarity", 120, 200),
    ):
        idx = np.arange(start, end)
        if lab in ("degree", "rarity"):
            idx = np.r_[idx, idx + 200]
        groups[lab] = idx[host_nms(raw_np[idx], ld_np[idx])]
    raw_soft = groups["soft"]
    common = {int(idx): i for i, idx in enumerate(groups["logdet"])}
    extras = [int(idx) for idx in raw_soft if int(idx) not in common]
    if extras:
        more = sol.basin_snap_gpu(
            raw[extras],
            src["pts_eval"],
            src["n_eval_of"],
            tgt["pts_eval"],
            tgt["n_eval_of"],
            tau_d=0.12,
            iters=6,
        )
        common.update({k: len(snap) + i for i, k in enumerate(extras)})
        union = torch.cat([snap, more])
    else:
        union = snap
    snap_soft = union[[common[int(idx)] for idx in raw_soft]]
    soft_keep = sol.se3_nms(snap_soft, soft[raw_soft], 3.0, 0.20, 20)
    soft_final = snap_soft[soft_keep]
    _, alt_tcd = sol.run_sc2_pcr_tcd(soft_final, src["pts_eval"], tgt["pts_eval"], 0.12)
    rec = dict(
        pre=as_list(modes),
        snapped=as_list(snap),
        keep=as_list(keep),
        picks=result["picks"],
        scores={k: as_list(v) for k, v in result["scores"].items()},
        separation=asdict(result["selection"]),
        sigma=result["sigma"],
        soft_after=as_list(soft_final),
        soft_tcd=as_list(alt_tcd),
        raw_idx={name: idx.tolist() for name, idx in groups.items()},
    )
    return rec, np.column_stack(
        (raw_np[:, :3, :].reshape(-1, 12), ld_np, soft_np)
    ).astype("<f4")


def metrics(r, bank, gt, archive):
    raw = np.broadcast_to(np.eye(4), (400, 4, 4)).copy()
    raw[:, :3, :] = bank[:, :12].reshape(-1, 3, 4)
    assert np.isfinite(bank).all()
    pre = np.array(r["pre"])
    snap = np.array(r["snapped"])
    end = snap[r["keep"]]
    assert np.array_equal(pre, raw[r["raw_idx"]["logdet"]])
    pre_ok = ok(pre, gt, True)
    sn_ok = ok(snap, gt, True)
    eligible = ok(end, gt, True)
    raw_ok = ok(raw, gt, True)
    alt = ok(r["soft_after"], gt, True)
    a = np.array(archive["after"])
    res = dict(
        raw=raw_ok.any(),
        raw_spectral=raw_ok[:200].any(),
        raw_greedy=raw_ok[200:].any(),
        snap=sn_ok.any(),
        nms20=eligible.any(),
        cap16=eligible[:16].any(),
        soft_nms20=alt.any(),
        soft_tcd=alt[np.argmax(r["soft_tcd"])],
        tcd16=eligible[:16][np.argmax(r["scores"]["tcd"][:16])],
        pre_reproduced=np.array_equal(pre, archive["before"]),
        cap16_reproduced=np.array_equal(end[:16], a),
        cap16_outcome_reproduced=eligible[:16].any() == ok(a, gt, True).any(),
    )
    for k, indices in r["raw_idx"].items():
        res["pre_" + k] = raw_ok[indices].any()
    assert res["pre_logdet"] == pre_ok.any()
    for k, i in r["picks"].items():
        res[k] = eligible[i]
    for k in (1, 3, 5, 10, 15, 16, 17, 18, 19, 20):
        res["post_at_" + str(k)] = eligible[:k].any()
        res["pre_at_" + str(k)] = pre_ok[:k].any()
    return {k: bool(v) for k, v in res.items()}


def load_bank(records, name):
    with np.load(OUT / f"raw_{name}.npz", allow_pickle=False) as z:
        assert len(z["keys"]) == len(records)
        assert all(r["key"] == k for r, k in zip(records, z["keys"], strict=True))
        return z["raw"]


def summarize():
    archived = read_rows("replay_eth_18271", 713)
    by_scene = {}
    comparisons = [
        ("cap16", "pre_logdet"),
        ("snap", "pre_logdet"),
        ("nms20", "snap"),
        ("nms20", "cap16"),
        ("full", "cap16"),
        ("full", "tcd"),
        ("full", "static_rarity"),
        ("full", "support"),
        ("pre_logdet", "pre_soft"),
        ("nms20", "soft_nms20"),
        ("tcd", "soft_tcd"),
        ("pre_logdet", "pre_spectral"),
        ("pre_logdet", "pre_greedy"),
    ]
    for scene in eth.SCENES:
        recs = [
            json.loads(line)
            for line in (OUT / f"trace_{scene}.jsonl").read_text().splitlines()
        ]
        bank = load_bank(recs, scene)
        by_scene[scene] = {}
        for r, raw in zip(recs, bank, strict=True):
            key = r["key"]
            assert key not in by_scene[scene] and key.startswith(scene + "/")
            arc = archived[key]
            by_scene[scene][key] = {
                name: metrics(r[name], raw[i], arc["gt"], arc[name])
                for i, name in enumerate(("one", "many"))
            }
    all_pairs = {k: v for d in by_scene.values() for k, v in d.items()}
    assert set(archived) == set(all_pairs)
    summary = {}
    for sc, records in {"all": all_pairs, **by_scene}.items():
        out = {}
        for name in ("one", "many"):
            masks = {
                m: np.array([v[name][m] for v in records.values()])
                for m in next(iter(records.values()))[name]
            }
            out[name] = dict(
                n=len(records),
                success={k: int(v.sum()) for k, v in masks.items()},
                paired={
                    a + "_vs_" + b: paired(masks[a], masks[b]) for a, b in comparisons
                },
            )
        out["many_vs_one"] = {
            m: paired(
                [v["many"][m] for v in records.values()],
                [v["one"][m] for v in records.values()],
            )
            for m in (
                "cap16",
                "nms20",
                "full",
                "tcd",
                "support",
                "static_rarity",
                "soft_tcd",
            )
        }
        summary[sc] = out
    write_json("proposal_summary.json", summary)
    write_json("proposal_pair_flags.json", all_pairs)
    for name in ("one", "many"):
        print(name, summary["all"][name]["success"])
        print(summary["all"][name]["paired"])
    print(summary["all"]["many_vs_one"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--smoke", type=int)
    args = p.parse_args()
    if not args.summarize:
        replay = read_rows("replay_eth_18271", 713)
        start = time.monotonic()
        count = 0
        for sc in eth.SCENES:
            target = OUT / f"trace_{sc}.jsonl"
            dest = OUT / f"raw_{sc}.npz"
            if target.exists() and dest.exists() and not args.smoke:
                continue
            scans = eth.precompute_scene_scans(str(ROOT / "data/ETH" / sc))
            records, banks = [], []
            for key, arc in replay.items():
                if not key.startswith(sc + "/"):
                    continue
                _, s, t = key.split("/")
                src, tgt = scans[int(s)], scans[int(t)]
                one, arr = evaluate(src, tgt, arc["torch_seed"], False, [])
                # Match the call order of the original verifier, including ray.
                draws = [len(src["pts_kp"])]
                draws.extend(
                    len(src["pts_eval"])
                    for p in (arc["sc_after"], arc["one"]["after"], arc["one"]["after"])
                    if len(p) > 1
                )
                many, arrk = evaluate(src, tgt, arc["torch_seed"], True, draws)
                r = dict(key=key, one=one, many=many)
                records.append(r)
                banks.append(np.stack((arr, arrk)))
                count += 1
                if count == 1 or count % 25 == 0:
                    print(key, count, round(time.monotonic() - start, 1), flush=True)
                if args.smoke:
                    for lab, raw in (("one", arr), ("many", arrk)):
                        m = metrics(r[lab], raw, arc["gt"], arc[lab])
                        print(
                            key, lab, {k: v for k, v in m.items() if "reproduced" in k}
                        )
                    if count >= args.smoke:
                        return
            path = Path(str(target) + ".tmp")
            path.write_text(
                "".join(
                    json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n"
                    for r in records
                )
            )
            tmp = Path(str(dest) + ".tmp")
            with tmp.open("wb") as f:
                np.savez_compressed(
                    f, keys=np.array([r["key"] for r in records]), raw=np.stack(banks)
                )
            tmp.replace(dest)
            path.replace(target)
            del scans
            torch.cuda.empty_cache()
    summarize()


if __name__ == "__main__":
    main()
