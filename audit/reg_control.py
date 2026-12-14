"""Score the very same post-refinement poses using RegScorer release 2.0.

Only the author's CLI is bypassed. Invoke its complete scoring method, including
voxelization, resampling, precomputation, model, sigmoid and score export.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile
import time
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import torch

from controlled import cases
from get_regscorer import verify
from indoor import chunks, read_chunk, SCENES, OUTPUT, seed_id
from indoor_data import read_ply
from replay import OUT, ROOT, eth
from summarize import read_rows


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def model(ref, save_path):
    verify(ref)
    sys.path.insert(0, str(ref / "regscorer"))
    source = ref / "regscorer" / "Score.py"
    tree = ast.parse(source.read_text(), str(source))
    # Upstream Score.py runs its demo directly on import. Load only the
    # verified import statements, load_snapshot and the regscorer class.
    allowed = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)
    tree.body = [x for x in tree.body if isinstance(x, allowed)]
    scope = {"__name__": "regscorer_verified_api", "__file__": str(source)}
    exec(compile(tree, str(source), "exec"), scope)
    set_seed(7351)
    cfg = SimpleNamespace(
        score_voxel=0.025,
        save_fn=str(save_path),
        weight_fn=str(ref / "epoch-2.pth.tar"),
    )
    return scope["regscorer"](cfg), scope["o3d"]


def synthetic():
    for source, n in (
        ("ablate", 200),
        ("paired", 220),
        ("anchor", 300),
        ("blind", 200),
    ):
        table = read_rows(source, n)
        for key, (x, y, _, _, _), seed, _, _ in cases(source, 50):
            r = table[key]
            poses = {"natural": np.array(r["after"], np.float32)}
            if "injected_only" in r:
                poses["injected_only"] = np.array(
                    r["injected_only"]["after"], np.float32
                )
            yield f"{source}/{key}", x, y, poses, seed + 14000000


def eth_scans():
    for scene in eth.SCENES:
        scans = {}
        for line in (OUT / f"trace_{scene}.jsonl").read_text().splitlines():
            r = json.loads(line)
            _, s, t = r["key"].split("/")
            for i in (s, t):
                if i not in scans:
                    scans[i] = eth.read_ply_xyz(
                        str(ROOT / "data/ETH" / scene / f"Hokuyo_{i}.ply")
                    )
            pools = {
                name: np.asarray(r[name]["snapped"], np.float32)[r[name]["keep"]]
                for name in ("one", "many")
            }
            seed = 11000000 + 10000 * eth.SCENES.index(scene) + int(s) * 100 + int(t)
            yield r["key"], scans[s], scans[t], pools, seed


def indoor_scans():
    for si, sc in enumerate(SCENES):
        with ZipFile(OUTPUT / f"{sc}.zip") as z:
            scans = {}
            for (p, keys), (q, keys2) in zip(
                chunks("projective", si), chunks("signed", si), strict=True
            ):
                assert keys == keys2
                proj, _ = read_chunk(p, keys)
                signed, _ = read_chunk(q, keys)
                for (i, j), a, b in zip(keys, proj, signed, strict=True):
                    for k in (i, j):
                        if k not in scans:
                            scans[k] = read_ply(z, sc, k)
                    pool = {
                        name: np.asarray(rec["snapped"], np.float32)[rec["keep"]]
                        for name, rec in (("projective", a), ("signed", b))
                    }
                    yield (
                        f"{sc}/{j}/{i}",
                        scans[j],
                        scans[i],
                        pool,
                        seed_id(si, i, j) + 12000000,
                    )


def fingerprint(pools):
    h = hashlib.sha256()
    for key, c in pools.items():
        h.update(key.encode())
        h.update(np.ascontiguousarray(c, dtype="<f4").tobytes())
    return h.hexdigest()


@torch.no_grad()
def evaluate(m, o3d, x, y, pools, seed, path):
    # Match the reference's direction: pc0 is the reference (target) and pc1 the source.
    def cloud(xyz):
        return o3d.geometry.PointCloud(
            o3d.utility.Vector3dVector(np.asarray(xyz, dtype=np.float64))
        )

    set_seed(seed)
    poses = np.concatenate(list(pools.values())).astype(np.float32)
    if path.exists():
        path.unlink()
    m.score(cloud(y), cloud(x), poses)
    score = np.load(path, allow_pickle=False).reshape(-1)
    assert len(score) == len(poses) and np.isfinite(score).all()
    assert (score >= 0).all() and (score <= 1).all()
    result = {}
    start = 0
    for name, p in pools.items():
        result[name] = score[start : start + len(p)].tolist()
        start += len(p)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=("synthetic", "eth", "indoor"))
    p.add_argument("--ref", type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    gen = {"synthetic": synthetic, "eth": eth_scans, "indoor": indoor_scans}[args.suite]
    out = OUT / f"regscorer_{args.suite}.jsonl"
    done = (
        {r["key"]: r for r in map(json.loads, out.read_text().splitlines())}
        if out.exists()
        else {}
    )
    start = time.monotonic()
    count = 0
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "scores.npy"
        m, o3d = model(args.ref.resolve(), path)
        for key, x, y, pools, seed in gen():
            digest = fingerprint(pools)
            if key in done and not args.smoke:
                assert digest == done[key]["input_digest"] and seed == done[key]["seed"]
                continue
            scores = evaluate(m, o3d, x, y, pools, seed, path)
            if args.smoke:
                test = evaluate(m, o3d, x, y, pools, seed, path)
                for name in scores:
                    assert np.allclose(test[name], scores[name], rtol=1e-5, atol=1e-6)
                    only = evaluate(m, o3d, x, y, {name: pools[name]}, seed, path)
                    assert np.allclose(only[name], scores[name], rtol=1e-4, atol=2e-5)
                print(
                    "Reference replay, separate-pool agreement",
                    key,
                    {k: len(v) for k, v in scores.items()},
                )
                return
            rec = dict(key=key, seed=seed, input_digest=digest, scores=scores)
            with out.open("a") as stream:
                stream.write(
                    json.dumps(rec, allow_nan=False, separators=(",", ":")) + "\n"
                )
            count += 1
            if count == 1 or count % 50 == 0:
                print(key, count, round(time.monotonic() - start, 1), flush=True)
            if args.limit and count >= args.limit:
                break
    print("Finished", args.suite, count, round(time.monotonic() - start, 1))


if __name__ == "__main__":
    main()
