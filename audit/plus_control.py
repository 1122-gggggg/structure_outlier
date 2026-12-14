"""Unmodified author SC2-PCR++ estimator and an explicitly frozen-pose FS-TCD control."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import torch

from author_control import reference
from controlled import cases, synthetic_inputs
from replay import OUT, ROOT, as_list, eth, sol


@torch.no_grad()
def run(matcher, src, tgt, pool, tau):
    """Labels are never provided. Frozen controls disable all pose updates."""
    x, y, fx, fy = src["pts_kp"], tgt["pts_kp"], src["f_kp"], tgt["f_kp"]
    # Author estimator handles correspondence search and FS-TCD internally.
    t, _, x0, y0 = matcher.estimator(x[None], y[None], fx[None], fy[None])
    assert torch.isfinite(t).all()
    snap = sol.basin_snap_gpu(
        t,
        src["pts_eval"],
        src["n_eval_of"],
        tgt["pts_eval"],
        tgt["n_eval_of"],
        tau_d=tau,
        iters=6,
    )
    _, legacy, _, _ = sol.build_correspondences_gpu(x, fx, y, fy)
    mismatch = int((legacy != y0[0]).any(1).sum())
    a = matcher.match_pair(x[None], y[None], fx[None], fy[None])
    picks = {}
    for name, cand in pool.items():
        c = torch.tensor(cand, device=x.device, dtype=x.dtype)
        # With the updates disabled, the reference selector uses only each given
        # pose, its relaxed matches and the spatial consistency score.
        with patch.object(matcher, "post_refinement", lambda T, *a, **kw: T):
            selected = matcher.select_best_trans(c[None], *a)
        if selected is None:  # no positive fitness, count as abstention / failure
            picks[name] = None
        else:
            idx = int((c - selected[0]).square().sum((1, 2)).argmin())
            assert torch.equal(c[idx], selected[0])
            picks[name] = idx
    return dict(
        direct=as_list(t[0]),
        direct_snap=as_list(snap[0]),
        changed_match_rows=mismatch,
        n_match=len(x0[0]),
        fixed_pool_picks=picks,
    )


def inputs(suite):
    if suite == "eth":
        for sc in eth.SCENES:
            path = ROOT / "data/ETH" / sc
            scans = eth.precompute_scene_scans(str(path))
            for p in eth.read_gt_log(path / "gt.log"):
                s, t = p["src_id"], p["tgt_id"]
                yield f"{sc}/{s}/{t}", scans[s], scans[t], 0.12
            del scans
            torch.cuda.empty_cache()
    else:
        for key, (x, y, _, ox, oy), _, _, _ in cases("ablate", 20):
            yield key, *synthetic_inputs(x, y, ox, oy), 0.14


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=["eth", "synthetic"])
    p.add_argument("--ref", type=Path)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    out = OUT / f"plus_{args.suite}.jsonl"
    done = (
        {json.loads(line)["key"] for line in out.read_text().splitlines()}
        if out.is_file()
        else set()
    )
    replay = {
        r["key"]: {n: r[n]["after"] for n in ("one", "many")}
        for r in map(
            json.loads,
            (OUT / f"replay_{args.suite}_18271.jsonl").read_text().splitlines(),
        )
    }
    count = 0
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as temp:
        _, matcher = reference(args.ref or Path(temp), plus=True)
        for key, x, y, tau in inputs(args.suite):
            if key in done:
                continue
            result = run(matcher, x, y, replay[key], tau)
            with out.open("a") as f:
                f.write(
                    json.dumps(
                        {"key": key, **result}, allow_nan=False, separators=(",", ":")
                    )
                    + "\n"
                )
            count += 1
            if count == 1 or count % 50 == 0:
                print(key, count, round(time.monotonic() - start, 1), flush=True)
            if args.limit and count >= args.limit:
                break
    print(f"Finished {count} in {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
