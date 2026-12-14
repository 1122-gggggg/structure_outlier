"""Counterfactual controls for the Day-1 generators. Never writes to results/."""

from __future__ import annotations

import argparse
import json
import time
from unittest.mock import patch

import numpy as np
import torch

from replay import OUT, as_list, dg, sol, syn

MULT = (2, 4, 6, 8, 12)


def centers(m, fixed):
    """Preserve original slots, filling the empty first row only for duplicates."""
    xy = [(0.0, 0.0)]
    for k in range(1, m):
        x = 7.5 * (k % 4)
        y = 7.5 * (k // 4 + int(k < 4))
        if fixed and 5 <= k <= 7:
            y = 0.0
        xy.append((x, y))
    return np.asarray(xy)


def ground(rng, cx, cy, count):
    return np.stack(
        [
            rng.uniform(cx + 1.5, cx + 5.5, size=count),
            rng.uniform(cy - 3, cy + 0.5, size=count),
            np.zeros(count, dtype=np.float32),
        ],
        axis=1,
    )


def tower(rng, m, extra_seed, fix_grid, independent):
    """Pair the 2x2 interventions by keeping all original RNG draws aligned."""
    slots = centers(m, fix_grid)
    x = [syn._make_tower(rng, 0.0, 0.0), syn._make_unique_anchor(rng, 3.5, -1.5)]
    x.append(ground(rng, 0.0, 0.0, 80))
    y = [syn._make_tower(rng, 0.0, 0.0), syn._make_unique_anchor(rng, 3.5, -1.5)]
    y.append(
        ground(np.random.default_rng(extra_seed), 0.0, 0.0, 80)
        if independent
        else x[-1]
    )
    for cx, cy in slots[1:]:
        y.append(syn._make_tower(rng, cx, cy, n_scale=1.20))
        y.append(ground(rng, cx, cy, 90))
    x, y = np.concatenate(x), np.concatenate(y)
    x = x + rng.normal(0, 0.015, x.shape).astype(np.float32)
    y = y + rng.normal(0, 0.015, y.shape).astype(np.float32)
    t = syn.random_se3(rng)
    R, b = t[:3, :3].astype(np.float32), t[:3, 3].astype(np.float32)
    ox = np.array([-4.0, -5.0, 2.5], np.float32)
    oy = np.array([-3.0, -6.5, 2.5], np.float32)
    return x, y @ R.T + b, t, ox, oy @ R.T + b


def blind_tower(seed, m, anchor):
    """Uniformly random true site. With the anchor off, its label is independent of the input."""
    rng = np.random.default_rng(seed)
    # No geometry, sensor location, array order, or nuisance randomness depends
    # on the random label in the null condition.
    idx = int(np.random.default_rng(seed + 1_000_000).integers(m))
    xy = centers(m, True)
    x = [syn._make_tower(rng, 0.0, 0.0), ground(rng, 0.0, 0.0, 80)]
    y = [
        np.concatenate([syn._make_tower(rng, a, b), ground(rng, a, b, 80)])
        for a, b in xy
    ]
    if anchor:
        r = np.random.default_rng(seed + 2_000_000)
        x.append(syn._make_unique_anchor(r, 3.5, -1.5))
        y.append(syn._make_unique_anchor(r, xy[idx, 0] + 3.5, xy[idx, 1] - 1.5))
    t = syn.random_se3(rng)
    R, b = t[:3, :3].astype(np.float32), t[:3, 3].astype(np.float32)
    ox = np.array([-4.0, -5.0, 2.5], np.float32)
    oy = np.array([-3.0, -6.5, 2.5], np.float32)
    x, y = np.concatenate(x), np.concatenate(y)
    x = x + rng.normal(0, 0.015, x.shape).astype(np.float32)
    y = y + rng.normal(0, 0.015, y.shape).astype(np.float32)
    gt = t.copy()
    gt[:3, 3] += gt[:3, :3] @ np.r_[xy[idx], 0.0]
    return (x, y @ R.T + b, gt, ox, oy @ R.T + b), idx, t


def anchor_view(original, n_anchor, shift=False):
    """Evenly spaced subsamples of both independently sampled anchors. Leave all other points untouched."""
    x, y, gt, ox, oy = original
    # 110 requested samples -> floor(71.5)+floor(38.5)=109 actual samples.
    n = int(0.65 * 110) + int(0.35 * 110)
    indices = np.linspace(0, n - 1, n_anchor, dtype=int)
    ya = y[-n:][indices].copy()
    if shift:
        ya += 2 * gt[:3, 0]
    return np.r_[x[:-n], x[-n:][indices]], np.r_[y[:-n], ya], gt, ox, oy


@torch.no_grad()
def synthetic_inputs(x, y, ox, oy, sign_free=False):
    def prepare(pts, origin, limit):
        ds, _ = syn.voxel_downsample(pts, 0.08)
        ev, _ = syn.voxel_downsample(pts, 0.12)
        if len(ev) > 4000:
            ev = ev[np.linspace(0, len(ev) - 1, 4000, dtype=int)]
        dt = torch.from_numpy(ds).cuda()
        et = torch.from_numpy(ev).cuda()
        idx = np.linspace(0, len(ds) - 1, min(len(ds), limit), dtype=int)
        ns = syn.estimate_normals_gpu(
            dt, radius=0.35, sensor_origin=None if sign_free else origin
        )
        if sign_free:
            feat = syn.compute_sign_invariant_fpfh_gpu(dt, ns)[idx]
        else:
            feat = syn.compute_multiscale_fpfh_gpu(dt, ns, idx)
        n = syn.estimate_normals_gpu(dt, et, radius=0.35, sensor_origin=None)
        f = syn.compute_sign_invariant_fpfh_gpu(et, n)
        kappa, _ = syn.compute_interiority_and_range_map(
            et, n, ctx_radius=0.60, sensor_origin=None
        )
        return dict(
            pts_kp=dt[idx],
            f_kp=feat,
            support=dt,
            pts_eval=et,
            n_eval_of=n,
            f_eval_si=f,
            kappa_int=kappa,
        )

    return prepare(x, ox, 2500), prepare(y, oy, 4500)


def select(M):
    k = len(M)
    u = (M + torch.eye(k, device=M.device) * 1e9).amin(dim=1)
    return int((u + 0.001 * (M / 10).tanh().mean(dim=1)).argmax())


@torch.no_grad()
def verify_variants(modes, scores, src, tgt, tau=0.14, snap=True):
    """Same modes and bandwidth for every scoring rule, also score after removing one term."""
    args = [
        value
        for a in (src, tgt)
        for value in (a["pts_eval"], a["n_eval_of"], a["f_eval_si"], a["kappa_int"])
    ]
    data, raw = [], []
    fn = dg._pairwise_margin_matrix
    original_scatter = torch.Tensor.scatter_add_

    def get_uncapped(dest, dim, nn, values, *a, **kw):
        # Intercept only the pre-cap 1-D scatter in the directional scorer.
        if dim == 0 and dest.ndim == values.ndim == 1:
            raw.append(values)
        return original_scatter(dest, dim, nn, values, *a, **kw)

    def traced(*a, **kw):
        data.append(a)
        return fn(*a, **kw)

    with (
        patch.object(dg, "_pairwise_margin_matrix", traced),
        patch.object(torch.Tensor, "scatter_add_", get_uncapped),
    ):
        best, d = dg.hodgerank_verify(
            modes, *args, tau_d=tau, v_eval=0.12, pre_scores=scores, do_basin_snap=snap
        )
    c = d["candidates"]
    _, tcd = sol.run_sc2_pcr_tcd(c, args[0], args[4], tau)
    ids = {
        "full": int((c - best).square().sum((1, 2)).argmin()),
        "tcd": int(tcd.argmax()),
        "first": 0,
    }
    if len(c) > 1:
        M = torch.tensor(d["M"], device=c.device)
        ids["mean"] = int(M.mean(1).argmax())
        s = data[0][0].sum(1) + data[1][0].sum(1)
        C = data[0][1].sum(1) + data[1][1].sum(1)
        ids["support"] = int(s.argmax())
        ids["net"] = int((s - 0.8 * C).argmax())
        assert len(raw) == 2 * len(c)
        sx, sy = torch.stack(raw[: len(c)]), torch.stack(raw[len(c) :])
        for uncapped, direction, other in ((sx, data[0], sy), (sy, data[1], sx)):
            S, _, idx, _, _ = direction
            totals = torch.zeros_like(other).scatter_add_(1, idx, uncapped)
            check = uncapped / totals.gather(1, idx).clamp(min=1.0)
            assert torch.allclose(check, S, atol=1e-5)
        ids["no_capacity"] = select(
            fn(sx, data[0][1], data[0][2], sy, data[0][4])
            + fn(sy, data[1][1], data[1][2], sx, data[1][4])
        )
        ids["static_rarity"] = int(
            sum(
                ((a[0] - 0.8 * a[1]) / (1 + 2 * a[4].square().sum(1))).sum(1)
                for a in data
            ).argmax()
        )
        ids["no_penalty"] = select(sum(fn(*a, lambda_c=0.0) for a in data))
        ids["no_novelty"] = select(sum(fn(*a, gamma=0.0) for a in data))

        def no_core(S, C, nn, S_other, K):
            v = S @ K.square()
            w = 1 / (1 + 2 * torch.minimum(v[:, None], v[None, :]))
            u = S - 0.8 * C
            return (w * (u[:, None] - u[None, :])).sum(-1)

        ids["no_attenuation"] = select(sum(no_core(*a) for a in data))
        ids["condorcet"] = int(
            (M + torch.eye(len(c), device=c.device) * 1e9).amin(1).argmax()
        )
    else:
        for rule in (
            "mean",
            "support",
            "net",
            "no_capacity",
            "static_rarity",
            "no_penalty",
            "no_novelty",
            "no_attenuation",
            "condorcet",
        ):
            ids[rule] = 0
    return dict(
        after=as_list(c),
        picks=ids,
        id=float(d["identifiability"]),
        tcd=as_list(tcd),
        margin=d.get("margin"),
        before=as_list(modes),
    )


@torch.no_grad()
def solve(src, tgt, seed):
    torch.manual_seed(seed)
    X, Y, s, t = sol.build_correspondences_gpu(
        src["pts_kp"], src["f_kp"], tgt["pts_kp"], tgt["f_kp"]
    )
    a, b, s2 = sol.build_compatibility_matrices(X, Y, 0.14)
    nx = syn.estimate_normals_gpu(src["support"], X, radius=0.35, sensor_origin=None)
    ny = syn.estimate_normals_gpu(tgt["support"], Y, radius=0.35, sensor_origin=None)
    modes, scores, _ = dg.extract_submodular_modes(
        X,
        Y,
        src["f_kp"][s],
        nx,
        tgt["f_kp"][t],
        ny,
        a,
        b,
        s2,
        inlier_thresh=0.14,
        top_k_modes=20,
    )
    res = verify_variants(modes, scores, src, tgt)
    res["n_corr"] = len(X)
    return res


def cases(suite, n):
    if suite in ("paired", "ablate"):
        rng = np.random.default_rng(2026)
        for m in MULT:
            for j in range(20):
                inputs = syn.generate_scenario_a(rng, m)
                if suite == "ablate":
                    yield f"A/{m}/{j}", inputs, 18271 + 100 * m + j, False, {}
        for m in MULT:
            for j in range(20):
                saved = rng.bit_generator.state
                orig = syn.generate_scenario_b(rng, m)
                seed = 28271 + 100 * m + j
                if suite == "ablate":
                    yield f"B/{m}/{j}", orig, seed, False, {}
                    continue
                for grid, ind, name in [
                    (False, False, "sanity"),
                    (False, True, "independent"),
                    (True, False, "grid"),
                    (True, True, "both"),
                ]:
                    rc = np.random.default_rng()
                    rc.bit_generator.state = saved
                    inputs = tower(rc, m, seed + 100000, grid, ind)
                    if name == "sanity":
                        assert all(
                            np.array_equal(a, b)
                            for a, b in zip(inputs, orig, strict=True)
                        )
                    elif grid and m < 6:
                        # The two layouts coincide, verified separately by tests.
                        continue
                    else:
                        yield f"{name}/{m}/{j}", inputs, seed, False, {}
    elif suite == "anchor":
        for j in range(n):
            seed = 812000 + j
            orig = syn.generate_scenario_a(np.random.default_rng(seed), 8)
            for k in (0, 27, 55, 109):
                yield f"A{k}/8/{j}", anchor_view(orig, k), seed, False, {}
            yield f"Ashift/8/{j}", anchor_view(orig, 109, True), seed, False, {}
            yield f"Asi/8/{j}", orig, seed, True, {}
    elif suite == "blind":
        for m in (4, 8):
            for j in range(n):
                seed = 912000 + 1000 * m + j
                for flag in (False, True):
                    inp, idx, frame = blind_tower(seed, m, flag)
                    yield (
                        f"B{int(flag)}/{m}/{j}",
                        inp,
                        seed,
                        False,
                        dict(site=idx, frame=frame.tolist()),
                    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=["paired", "anchor", "blind", "ablate"])
    p.add_argument("--trials", type=int, default=50)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    out = OUT / f"{args.suite}.jsonl"
    done = (
        {json.loads(line)["key"] for line in out.read_text().splitlines()}
        if out.is_file()
        else set()
    )
    start = time.monotonic()
    count = 0
    for key, (x, y, gt, ox, oy), seed, si, meta in cases(args.suite, args.trials):
        if key in done:
            continue
        src, tgt = synthetic_inputs(x, y, ox, oy, sign_free=si)
        res = solve(src, tgt, seed)
        # Separate oracle-supplied challenge: these candidates must NEVER enter the end-to-end result.
        if args.suite in ("anchor", "blind"):
            torch.manual_seed(seed + 9_000_000)
            if args.suite == "anchor":
                proposals = np.stack([gt, gt])
                proposals[1, :3, 3] += 2 * gt[:3, 0]
            else:
                frame = np.array(meta["frame"])
                slots = centers(int(key.split("/")[1]), True)
                proposals = np.tile(frame, (len(slots), 1, 1))
                proposals[:, :3, 3] += slots @ frame[:3, :2].T
            order = np.random.default_rng(seed + 8_000_000).permutation(len(proposals))
            frozen = torch.tensor(proposals[order], dtype=torch.float32, device="cuda")
            res["injected_only"] = verify_variants(frozen, None, src, tgt, snap=False)
        record = dict(key=key, gt=gt.tolist(), seed=seed, sign_free=si, **meta, **res)
        with out.open("a") as f:
            f.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
        count += 1
        if count == 1 or count % 25 == 0:
            print(key, count, round(time.monotonic() - start, 1), flush=True)
        if args.limit and count >= args.limit:
            break
    print(f"Finished {count} in {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
