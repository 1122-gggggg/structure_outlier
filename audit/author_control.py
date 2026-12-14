"""Test the unmodified reference SC2-PCR solver with Day-1 matches. No timing claims."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
import tempfile
import time
import urllib.request
from unittest.mock import patch

import numpy as np
import torch

from replay import OUT, as_list, dg, eth, sol, syn, ROOT


def reference(directory, plus=False):
    """Use the pinned MIT release and verify every file before importing."""
    lock = json.loads(
        (
            ROOT / "audit" / ("plus_reference.json" if plus else "sc2_reference.json")
        ).read_text()
    )
    for rel, digest in lock["sha256"].items():
        p = directory / rel
        if not p.exists():
            url = f"https://raw.githubusercontent.com/{lock['repo']}/{lock['revision']}/{rel}"
            with urllib.request.urlopen(url, timeout=45) as r:
                payload = r.read()
            if hashlib.sha256(payload).hexdigest() != digest:
                raise ValueError(f"Reference download changed: {rel}")
            p.parent.mkdir(exist_ok=True, parents=True)
            p.write_bytes(payload)
        if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Reference file changed: {rel}")
    sys.path.insert(0, str(directory))
    lib = importlib.import_module("SC2_PCR")
    cfg = json.loads(
        (
            directory / next(name for name in lock["sha256"] if name.endswith(".json"))
        ).read_text()
    )
    keys = (
        "inlier_threshold",
        "num_node",
        "use_mutual",
        "d_thre",
        "num_iterations",
        "ratio",
        "nms_radius",
        "max_points",
        "k1",
        "k2",
    )
    if plus:
        keys += ("FS_TCD_thre", "relax_match_num", "NS_by_IC")
    matcher = lib.Matcher(**{k: cfg[k] for k in keys})
    return lib, matcher


@torch.no_grad()
def author_pair(lib, matcher, src, tgt, seed, is_eth):
    # No ground truth in registration. Preserve the reference's 0.10 m threshold
    # because it uses a different (1.2 m) post-refinement for all other values.
    kw = (
        {"max_k": 3, "ratio_gate": 0.88, "max_total": 6000}
        if is_eth
        else {"max_k": 4, "ratio_gate": 0.86, "max_total": 5000}
    )
    tau = 0.12 if is_eth else 0.14
    args = [src["pts_kp"], src["f_kp"], tgt["pts_kp"], tgt["f_kp"]]
    results = {}
    for j, (name, matches) in enumerate(
        [
            ("one", sol.build_correspondences_gpu(*args)),
            ("many", sol.build_correspondences_entropy_topk(*args, **kw)),
        ]
    ):
        x, y, _, _ = matches
        torch.manual_seed(seed + j)
        raw = []
        rigid = lib.rigid_transform_3d

        def trace_svd(*a, **kwargs):
            poses = rigid(*a, **kwargs)
            if not raw:
                raw.append(poses)
            return poses

        with patch.object(lib, "rigid_transform_3d", trace_svd):
            direct = matcher.SC2_PCR(x[None], y[None])[0]
        pool = raw[0]
        assert len(pool) == int(matcher.ratio * len(x))
        # Additional hybrid controls use the author's unrefined proposals.
        # Rank by its count criterion, refine 20 after NMS, keep <=16, same as Day 1.
        counts = []
        for part in pool.split(200):
            pred = x @ part[:, :3, :3].transpose(1, 2) + part[:, None, :3, 3]
            counts.append(
                ((pred - y).norm(dim=-1) < matcher.inlier_threshold).sum(dim=1)
            )
        score = torch.cat(counts).float()
        idx = sol.se3_nms(pool, score, 5.0, 0.35, 20)
        eval_args = [
            src["pts_eval"],
            src["n_eval_of"],
            tgt["pts_eval"],
            tgt["n_eval_of"],
        ]
        snapped = sol.basin_snap_gpu(
            torch.cat((direct[None], pool[idx])), *eval_args, tau_d=tau, iters=6
        )
        keep = sol.se3_nms(snapped[1:], score[idx], 3.0, 0.2, 16)
        cand = snapped[1:][keep]
        _, tcd = sol.run_sc2_pcr_tcd(cand, src["pts_eval"], tgt["pts_eval"], tau)
        chosen, diag = dg.hodgerank_verify(
            cand,
            src["pts_eval"],
            src["n_eval_of"],
            src["f_eval_si"],
            src["kappa_int"],
            tgt["pts_eval"],
            tgt["n_eval_of"],
            tgt["f_eval_si"],
            tgt["kappa_int"],
            tau_d=tau,
            v_eval=0.12,
            do_basin_snap=False,
        )
        results[name] = dict(
            direct=as_list(direct),
            direct_snap=as_list(snapped[0]),
            n_corr=len(x),
            n_raw=len(pool),
            after=as_list(cand),
            tcd=as_list(tcd),
            winner=int((cand - chosen).square().sum((1, 2)).argmin()),
            id=float(diag["identifiability"]),
            seed=seed + j,
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ref", type=Path, help="Optional existing pinned SC2-PCR checkout"
    )
    parser.add_argument("--suite", choices=("eth", "synthetic"), default="eth")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    out = OUT / f"author_{args.suite}.jsonl"
    done = (
        {json.loads(line)["key"] for line in out.read_text().splitlines()}
        if out.exists()
        else set()
    )
    count = 0
    start = time.monotonic()

    def run(key, x, y, gt, seed):
        nonlocal count
        if key in done:
            return
        result = author_pair(lib, matcher, x, y, seed, args.suite == "eth")
        record = {"key": key, "gt": gt.tolist(), **result}
        with out.open("a") as f:
            f.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
        count += 1
        if count == 1 or count % 25 == 0:
            print(key, count, round(time.monotonic() - start, 1), flush=True)
        if args.limit and count >= args.limit:
            raise SystemExit

    with tempfile.TemporaryDirectory() as tmp:
        lib, matcher = reference(args.ref or Path(tmp))
        if args.suite == "eth":
            for si, sc in enumerate(eth.SCENES):
                directory = ROOT / "data/ETH" / sc
                scans = eth.precompute_scene_scans(str(directory))
                for i, pair in enumerate(eth.read_gt_log(directory / "gt.log")):
                    s, t = pair["src_id"], pair["tgt_id"]
                    run(
                        f"{sc}/{s}/{t}",
                        scans[s],
                        scans[t],
                        pair["T_gt"],
                        58271 + si * 2000 + i * 2,
                    )
                del scans
                torch.cuda.empty_cache()
        else:
            from controlled import synthetic_inputs

            rng = np.random.default_rng(2026)
            for si, gen in enumerate(
                [syn.generate_scenario_a, syn.generate_scenario_b]
            ):
                for m in (2, 4, 6, 8, 12):
                    for j in range(20):
                        a, b, gt, ox, oy = gen(rng, m)
                        key = f"{'AB'[si]}/{m}/{j}"
                        if key not in done:
                            x, y = synthetic_inputs(a, b, ox, oy)
                            run(key, x, y, gt, 68271 + 10000 * si + 100 * m + 2 * j)
    print(f"Finished {count} in {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
