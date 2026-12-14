"""Seeded replay of Day 1. Capture poses for independent evaluation without editing the original code."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_eth_benchmark as eth  # noqa: E402
from scripts import run_synthetic_phase_transition as syn  # noqa: E402
from src import doppelgangers_3d as dg  # noqa: E402
from src import solvers as sol  # noqa: E402

OUT = ROOT / "audit/out"


def as_list(t):
    return t.detach().cpu().tolist()


def capture(module, fn, args, seed):
    """Pass through calls unchanged. Additional calculations are only run after inference."""
    calls, matrices, proposals, selections = [], [], [], []

    def record_verify(*a, **kw):
        result = dg.hodgerank_verify(*a, **kw)
        calls.append((a, result))
        return result

    def record_corr(*a, **kw):
        result = sol.build_compatibility_matrices(*a, **kw)
        matrices.append(a[:2])
        return result

    def record_extract(*a, **kw):
        result = dg.extract_submodular_modes(*a, **kw)
        proposals.append(result[0])
        return result

    def record_error(t, gt):
        selections.append(t)
        return sol.pose_error(t, gt)

    torch.manual_seed(seed)
    with (
        patch.object(module, "hodgerank_verify", record_verify),
        patch.object(module, "build_compatibility_matrices", record_corr),
        patch.object(module, "extract_submodular_modes", record_extract),
        patch.object(module, "pose_error", record_error),
    ):
        log = fn(*args)
    assert len(proposals) == len(matrices) == 2
    is_eth = module is eth
    assert len(calls) == (4 if is_eth else 2)
    if is_eth:
        # Original evaluate_pair logs 10 deployed estimates, then queries its oracle.
        log["poses"] = dict(
            zip(eth.METHODS[:10], as_list(torch.stack(selections[:10])), strict=True)
        )
        for entry in log["methods"].values():
            del entry[
                "time_ms"
            ]  # This is an instrumented run, never a latency benchmark.
    else:
        log = {"original": log}
    log["torch_seed"] = seed
    gt = args[2]
    log["gt"] = gt.tolist()
    tau = 0.12 if is_eth else 0.14
    for name, call, (x, y), modes in zip(
        ("one", "many"),
        (calls[1 if is_eth else 0], calls[-1]),
        matrices,
        proposals,
        strict=True,
    ):
        a, (winner, diag) = call
        cand = diag["candidates"]
        _, scores = sol.run_sc2_pcr_tcd(cand, a[1], a[5], trunc_dist=tau)
        win = int(torch.argmin((cand - winner).square().sum(dim=(1, 2))))
        rec = {
            "before": as_list(modes),
            "after": as_list(cand),
            "winner": win,
            "tcd": as_list(scores),
            "id": float(diag["identifiability"]),
            "n_corr": len(x),
            "margin": diag.get("margin"),
        }
        if len(cand) > 1:
            support = diag["Sx"].sum(1) + diag["Sy"].sum(1)
            penalty = diag["Cx"].sum(1) + diag["Cy"].sum(1)
            rec.update(
                support=support.tolist(),
                penalty=penalty.tolist(),
                mean=diag["M"].mean(axis=1).tolist(),
                curl=diag["curl_ratio"],
            )
        # Count the support for the known transform only after all pose selections.
        g = torch.as_tensor(gt, device=x.device, dtype=x.dtype)
        residuals = (x @ g[:3, :3].T + g[:3, 3] - y).norm(dim=1)
        rec["inliers"] = int((residuals < tau).sum())
        rec["sources_inlier"] = int(torch.unique(x[residuals < tau], dim=0).shape[0])
        log[name] = rec
    if is_eth:
        a, (_, diag) = calls[0]
        log["sc_after"] = as_list(diag["candidates"])
        log["ray_id"] = float(calls[2][1][1]["identifiability"])
    return log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["eth", "synthetic"])
    parser.add_argument("--seed", type=int, default=18271)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    out = OUT / f"replay_{args.suite}_{args.seed}.jsonl"
    OUT.mkdir(exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            done.add(json.loads(line)["key"])
    print(
        f"{torch.__version__}, {torch.cuda.get_device_name()}, {len(done)} saved",
        flush=True,
    )
    start = time.monotonic()
    count = 0

    def run(key, module, fn, inputs, seed):
        nonlocal count
        if key in done:
            return
        log = capture(module, fn, inputs, seed)
        with out.open("a") as stream:
            stream.write(
                json.dumps({"key": key, **log}, allow_nan=False, separators=(",", ":"))
                + "\n"
            )
        count += 1
        if count == 1 or count % 25 == 0:
            print(key, count, round(time.monotonic() - start, 1), flush=True)
        if args.limit and count >= args.limit:
            raise SystemExit

    if args.suite == "eth":
        for sc_idx, scene in enumerate(eth.SCENES):
            directory = ROOT / "data/ETH" / scene
            scans = eth.precompute_scene_scans(str(directory))
            for i, pair in enumerate(eth.read_gt_log(directory / "gt.log")):
                s, t = pair["src_id"], pair["tgt_id"]
                run(
                    f"{scene}/{s}/{t}",
                    eth,
                    eth.evaluate_pair,
                    (scans[s], scans[t], pair["T_gt"]),
                    args.seed + 1000 * sc_idx + i,
                )
            del scans
            torch.cuda.empty_cache()
    else:
        rng = np.random.default_rng(2026)
        for si, gen in enumerate((syn.generate_scenario_a, syn.generate_scenario_b)):
            for m in (2, 4, 6, 8, 12):
                for j in range(20):
                    inputs = gen(rng, m)
                    run(
                        f"{'AB'[si]}/{m}/{j}",
                        syn,
                        syn.run_trial,
                        inputs,
                        args.seed + si * 10000 + 100 * m + j,
                    )
    print(f"Finished {count} in {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
