"""Final-20 refinement screen for LogDet versus balanced seeding on frozen banks.

The 400 saved poses are inputs, not regenerated. Both rules use identical snapping,
NMS, verification, and evaluation. Ground truth is read only after inference.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from indoor_tables import as_poses
from replay import OUT, ROOT, as_list, eth
from src import registration_v2 as v2
from src.shortlist import choose, rankings
from summarize import ok, read_rows

METHODS = ("logdet", "balance_seed")
TAU = 0.12
VOXEL = 0.12


@torch.no_grad()
def refine_selected(raw, logdet, indices, src, tgt, priority):
    """Refine one immutable shortlist and evaluate it only after verification."""
    indices = np.asarray(indices, dtype=np.int64)
    assert raw.shape == (400, 4, 4) and logdet.shape == (400,)
    assert 0 < len(indices) <= 20 and len(np.unique(indices)) == len(indices)
    index_tensor = torch.as_tensor(indices, device=raw.device)
    selected = raw[index_tensor]
    if priority == "score":
        scores = logdet[index_tensor]
    elif priority == "rank":
        scores = torch.arange(
            len(indices), 0, -1, dtype=torch.float32, device=raw.device
        )
    else:
        raise ValueError(priority)

    snapped, keep = v2.refine(selected, scores, src, tgt, TAU, budget=20)
    final = snapped[keep]
    result = v2.verify(final, src, tgt, TAU, VOXEL)
    return dict(
        pre_indices=indices.tolist(),
        snapped=as_list(snapped),
        keep=as_list(keep),
        picks=result["picks"],
        scores={key: as_list(value) for key, value in result["scores"].items()},
        separation=asdict(result["selection"]),
        sigma=result["sigma"],
    )


def evaluate(record, raw, gt):
    """Attach labels after inference; indices always refer to the final pool."""
    indices = record["pre_indices"]
    final = np.asarray(record["snapped"])[record["keep"]]
    flags = {
        "pre_pool": bool(ok(raw[indices], gt, True).any()),
        "snap_pool": bool(ok(record["snapped"], gt, True).any()),
        "final_pool": bool(ok(final, gt, True).any()),
    }
    good = ok(final, gt, True)
    for name, index in record["picks"].items():
        flags[name] = bool(good[index])
    return flags


def run(scene_names, device, limit, output):
    archived = read_rows("replay_eth_18271", 713)
    output.mkdir(parents=True, exist_ok=True)
    count = 0
    for scene in scene_names:
        path = output / f"{scene}.jsonl"
        done = (
            {json.loads(line)["id"] for line in path.read_text().splitlines()}
            if path.exists()
            else set()
        )
        with np.load(OUT / f"raw_{scene}.npz", allow_pickle=False) as data:
            keys = data["keys"]
            banks = data["raw"]
        jobs = [
            (key, bank)
            for key, bank in zip(keys, banks, strict=True)
            if any(
                f"{key}/{mode}/{method}" not in done
                for mode in ("one", "many")
                for method in METHODS
            )
        ]
        if not jobs:
            continue
        scans = eth.precompute_scene_scans(str(ROOT / "data/ETH" / scene), device)
        with path.open("a") as stream:
            for key, bank in jobs:
                _, source, target = str(key).split("/")
                src, tgt = scans[int(source)], scans[int(target)]
                for version, mode in enumerate(("one", "many")):
                    poses = as_poses(bank[version])
                    raw = torch.as_tensor(poses, dtype=torch.float32, device=device)
                    logdet_np = bank[version, :, 12].astype(float)
                    soft_np = bank[version, :, 13].astype(float)
                    logdet = torch.as_tensor(
                        logdet_np, dtype=torch.float32, device=device
                    )
                    seed = archived[key]["torch_seed"] + version * 100000
                    orders = dict(rankings(logdet_np, soft_np, seed))
                    for method in METHODS:
                        identifier = f"{key}/{mode}/{method}"
                        if identifier in done:
                            continue
                        indices = choose(poses, orders[method])
                        record = refine_selected(
                            raw,
                            logdet,
                            indices,
                            src,
                            tgt,
                            "score" if method == "logdet" else "rank",
                        )
                        record["evaluation"] = evaluate(
                            record, poses, archived[key]["gt"]
                        )
                        record.update(
                            id=identifier,
                            key=str(key),
                            scene=scene,
                            mode=mode,
                            method=method,
                            seed=seed,
                            tau=TAU,
                            voxel=VOXEL,
                        )
                        stream.write(json.dumps(record, allow_nan=False) + "\n")
                        stream.flush()
                        count += 1
                        print(
                            identifier,
                            record["evaluation"]["static_rarity"],
                            record["evaluation"]["final_pool"],
                            flush=True,
                        )
                        if limit and count >= limit:
                            return
        del scans
        if device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", nargs="+", default=eth.SCENES)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", default=OUT / "refine_shortlist", type=Path)
    args = parser.parse_args()
    unknown = set(args.scenes) - set(eth.SCENES)
    if unknown:
        parser.error(f"Unknown scenes: {sorted(unknown)}")
    run(args.scenes, args.device, args.limit, args.output)
