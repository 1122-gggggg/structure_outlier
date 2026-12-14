"""Independent 3DMatch / 3DLoMatch transfer study. See INDOOR_PROTOCOL.md.

Stage 1 and 2 receive scans and a seed only. Evaluation starts after all
pose predictions. Each scene file is atomically committed in small chunks.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import tempfile
import time
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

from author_control import reference
from indoor_data import labels, read_ply, validate_downloads
from get_3dmatch import SCENES, OUTPUT
from replay import dg, eth, sol, as_list, ROOT, OUT
from src import registration_v2 as v2

TAU = 0.10
VOXEL = 0.075
CHUNK = 50


def subsample(x, n, rng):
    if len(x) <= n:
        return x
    return x[np.sort(rng.choice(len(x), n, replace=False))]


@torch.no_grad()
def prepare(xyz, seed, frontend):
    rng = np.random.default_rng(seed)
    ds = subsample(eth.voxel_downsample(xyz, 0.05)[0], 12000, rng)
    idx = subsample(np.arange(len(ds)), 5000, rng)
    ev = subsample(eth.voxel_downsample(xyz, VOXEL)[0], 3000, rng)
    assert len(idx) >= 250 and len(ev) >= 100
    d = torch.as_tensor(ds, device="cuda")
    e = torch.as_tensor(ev, device="cuda")
    n = eth.estimate_normals_gpu(d, radius=0.15, sensor_origin=None)
    if frontend == "projective":
        f = eth.compute_sign_invariant_fpfh_gpu(d, n, radii=(0.15, 0.30))[idx]
    elif frontend == "signed":
        ns = eth.estimate_normals_gpu(
            d, radius=0.15, sensor_origin=np.zeros(3, np.float32)
        )
        f = eth.compute_multiscale_fpfh_gpu(d, ns, idx, radii=(0.15, 0.30))
    else:
        raise ValueError(frontend)
    ne = eth.estimate_normals_gpu(d, e, radius=0.15, sensor_origin=None)
    fe = eth.compute_sign_invariant_fpfh_gpu(e, ne, radii=(0.15, 0.30))
    k, _ = eth.compute_interiority_and_range_map(
        e, ne, ctx_radius=0.45, sensor_origin=None
    )
    return dict(
        pts_kp=d[idx],
        f_kp=f,
        n_kp_of=n[idx],
        pts_eval=e,
        n_eval_of=ne,
        f_eval_si=fe,
        kappa_int=k,
    )


class NoFitness(Exception):
    """The reference returns None when no candidate has positive fitness."""


@torch.no_grad()
def reference_estimate(matcher, src, tgt, frozen):
    args = tuple(
        v[None] for v in (src["pts_kp"], tgt["pts_kp"], src["f_kp"], tgt["f_kp"])
    )
    trace = []
    select = matcher.select_best_trans

    def capture(seed_trans, *a, **kw):
        trace.append((seed_trans[0], a))
        t = select(seed_trans, *a, **kw)
        if t is None:
            raise NoFitness
        return t

    with patch.object(matcher, "select_best_trans", capture):
        try:
            trans = matcher.estimator(*args)[0][0]
            assert torch.isfinite(trans).all()
        except NoFitness:
            trans = None
    assert len(trace) == 1 and len(trace[0][1]) == 5
    seeds, match = trace[0]
    # No pose updates in the frozen-pool control.
    with patch.object(matcher, "post_refinement", lambda T, *a, **kw: T):
        chosen = select(frozen[None], *match)
    if chosen is None:
        index = None
    else:
        index = int((frozen - chosen[0]).square().sum((1, 2)).argmin())
        assert torch.equal(chosen[0], frozen[index])
    # Alternative bank depends solely on the author's generation order.
    priority = torch.arange(len(seeds), 0, -1, dtype=torch.float32, device=seeds.device)
    keep = sol.se3_nms(seeds, priority, 5.0, 0.35, 20)
    snap, keep2 = v2.refine(seeds[keep], priority[keep], src, tgt, TAU)
    return trans, index, snap[keep2]


@torch.no_grad()
def solve(src, tgt, seed, matcher):
    torch.manual_seed(seed)
    trace = []

    def raw_candidates(p, values, *a, **kw):
        indices = sol.se3_nms(p, values, *a, **kw)
        trace.append((p, values, indices))
        return indices

    with patch.object(dg, "se3_nms", raw_candidates):
        modes, values, meta = v2.propose(src, tgt, seed, tau=TAU, budget=20)
    raw, score, preidx = trace[0]
    assert len(trace) == 1 and len(raw) == 400
    snap, keep = v2.refine(modes, values, src, tgt, TAU)
    end = snap[keep]
    r = v2.verify(end, src, tgt, TAU, VOXEL, ablations=True)
    ref, idx, bank = reference_estimate(matcher, src, tgt, end)
    r["picks"]["fs"] = idx
    x, y, _, _ = sol.build_correspondences_gpu(
        src["pts_kp"], src["f_kp"], tgt["pts_kp"], tgt["f_kp"]
    )
    simple = sol.eval_correspondence_score(raw, x, y, TAU)
    saved = torch.cat(
        [raw[:, :3, :].reshape(-1, 12), score[:, None], simple[:, None]], 1
    )
    assert torch.isfinite(saved).all()
    rec = dict(
        n_src=len(src["pts_kp"]),
        n_tgt=len(tgt["pts_kp"]),
        n_eval=len(src["pts_eval"]) + len(tgt["pts_eval"]),
        meta=meta,
        pre_indices=as_list(preidx),
        snapped=as_list(snap),
        keep=as_list(keep),
        picks=r["picks"],
        scores={k: as_list(v) for k, v in r["scores"].items()},
        separation=asdict(r["selection"]),
        sigma=r["sigma"],
        author=None if ref is None else as_list(ref),
        independent_bank=as_list(bank),
    )
    return rec, saved.cpu().numpy(), bank, x, y


@torch.no_grad()
def evaluate_geometry(src, tgt, bank, x, y, gt):
    p = torch.cat(
        [torch.as_tensor(gt, device=bank.device, dtype=bank.dtype)[None], bank]
    )
    _, s = sol.run_sc2_pcr_tcd(p, src["pts_eval"], tgt["pts_eval"], TAU)
    r = x @ p[:, :3, :3].transpose(1, 2) + p[:, None, :3, 3] - y
    counts = (r.norm(dim=-1) < TAU).sum(1)
    return dict(tcd=as_list(s), supported=as_list(counts))


def identity(frontend):
    files = [
        "audit/indoor.py",
        "audit/indoor_data.py",
        "audit/author_control.py",
        "audit/plus_reference.json",
        "audit/out/indoor_protocol.sha256",
        "src/registration_v2.py",
        "src/solvers.py",
        "src/doppelgangers_3d.py",
        "src/features_gpu.py",
    ]
    return dict(
        frontend=frontend,
        sha256={f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files},
    )


def chunks(frontend, si):
    scene = SCENES[si]
    pairs = labels(scene)[1]
    keys = list(pairs)
    for start in range(0, len(keys), CHUNK):
        path = OUT / f"indoor_{frontend}" / f"{si:02d}_{start:04d}.npz"
        yield path, keys[start : start + CHUNK]


def read_chunk(path, keys):
    with np.load(path, allow_pickle=False) as data:
        r = json.loads(data["json"].tobytes())
        raw = data["raw"]
    assert [tuple(d["pair"]) for d in r] == keys and raw.shape == (len(keys), 400, 14)
    assert np.isfinite(raw).all()
    return r, raw


def seed_id(si, i, j):
    return 710000 + 10000 * si + 100 * i + j


def run(frontend, matcher, smoke):
    path = OUT / f"indoor_{frontend}"
    if not smoke:
        path.mkdir(exist_ok=True, parents=True)
        meta = path / "identity.json"
        lock = identity(frontend)
        if meta.exists():
            assert json.loads(meta.read_text()) == lock, "Refusing to mix revisions"
        else:
            assert not list(path.glob("*.npz"))
            meta.write_text(json.dumps(lock, indent=2) + "\n")
    start = time.monotonic()
    total = 0
    for si, scene in enumerate(SCENES):
        n, pairs = labels(scene)
        jobs = []
        for out, keys in chunks(frontend, si):
            if out.exists() and not smoke:
                read_chunk(out, keys)
            else:
                jobs.append((out, keys))
        if not jobs:
            continue
        indices = sorted({x for _, keys in jobs for k in keys for x in k})
        if smoke:
            indices = sorted({x for k in jobs[0][1][:smoke] for x in k})
        print(frontend, si, scene, len(indices), n, flush=True)
        with ZipFile(OUTPUT / f"{scene}.zip") as z:
            scans = {
                j: prepare(read_ply(z, scene, j), 350000 + 1000 * si + j, frontend)
                for j in indices
            }
        for out, keys in jobs:
            records, raws = [], []
            for i, j in keys:
                src, tgt = scans[j], scans[i]
                seed = seed_id(si, i, j)
                rec, raw, bank, x, y = solve(src, tgt, seed, matcher)
                rec["diagnostic"] = evaluate_geometry(
                    src, tgt, bank, x, y, pairs[i, j]["gt"]
                )
                rec["pair"] = [i, j]
                records.append(rec)
                raws.append(raw)
                total += 1
                if smoke:
                    print(
                        "smoke",
                        i,
                        j,
                        len(rec["keep"]),
                        len(bank),
                        rec["n_src"],
                        rec["n_tgt"],
                        raw.shape,
                    )
                    if total >= smoke:
                        return
            payload = json.dumps(
                records, allow_nan=False, separators=(",", ":")
            ).encode()
            tmp = out.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                np.savez_compressed(
                    stream, json=np.frombuffer(payload, dtype="u1"), raw=np.stack(raws)
                )
            read_chunk(tmp, keys)
            tmp.replace(out)
            print(si, out.name, total, round(time.monotonic() - start, 1), flush=True)
        del scans
        torch.cuda.empty_cache()
    print("Finished", frontend, total, round(time.monotonic() - start, 1), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("frontend", choices=["projective", "signed"])
    p.add_argument("--ref", type=Path)
    p.add_argument("--smoke", type=int, choices=range(1, 51), metavar="1..50")
    args = p.parse_args()
    validate_downloads()
    with tempfile.TemporaryDirectory() as tmp:
        _, matcher = reference(args.ref or Path(tmp), plus=True)
        run(args.frontend, matcher, args.smoke)


if __name__ == "__main__":
    main()
