"""Post-hoc geometry diagnostic. Ground truth is used here for evaluation only."""

from __future__ import annotations

import csv
import json

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from check_original import OUT, ROOT, SCENES, paired, write_json


def transform_errors(poses, gt):
    p, g = np.asarray(poses, dtype=np.float64), np.asarray(gt, dtype=np.float64)
    diff = p[..., :3, :3] @ g[:3, :3].T
    angle = np.rad2deg(
        np.arccos(np.clip((np.trace(diff, axis1=-2, axis2=-1) - 1) / 2, -1, 1))
    )
    trans = np.linalg.norm(p[..., :3, 3] - g[:3, 3], axis=-1)
    return angle, trans


def tcd(x, y, pose):
    # Independent double-precision symmetric truncated nearest-neighbor score.
    z = x @ pose[:3, :3].T + pose[:3, 3]

    def score(a, b):
        d = cKDTree(b).query(a, distance_upper_bound=0.12)[0]
        return np.maximum(1.0 - (d / 0.12) ** 2, 0.0).sum()

    return score(z, y) + score(y, z)


def load_eval(scene, i):
    # Reconstruct the evaluation voxels independently in sorted z/y/x order.
    p = ROOT / "data/ETH" / scene / f"Hokuyo_{i}.ply"
    with p.open("rb") as f:
        while f.readline().strip() != b"end_header":
            if f.tell() > 2048:
                raise ValueError("missing PLY header")
        xyz = np.fromfile(f, dtype="<f4").reshape(-1, 3)
    ijk = np.floor(xyz / 0.12).astype(np.int64)
    order = np.lexsort(ijk.T)
    sorted_ijk = ijk[order]
    starts = np.r_[0, np.where((np.diff(sorted_ijk, axis=0) != 0).any(axis=1))[0] + 1]
    groups = np.add.reduceat(xyz[order].astype(np.float64), starts, axis=0)
    centroids = (groups / np.diff(np.r_[starts, len(order)])[:, None]).astype(
        np.float32
    )
    return centroids[
        np.linspace(0, len(centroids) - 1, min(3000, len(centroids)), dtype=int)
    ].astype(float)


def main():
    orig = json.loads((ROOT / "results/eth_results.json").read_text())["records"]
    author = {
        v["key"]: v
        for v in map(json.loads, (OUT / "author_eth.jsonl").read_text().splitlines())
    }
    assert len(orig) == len(author) == 713
    high = set(np.argsort([-r["rho_alias"] for r in orig], kind="stable")[:178])
    rows = []
    for scene in SCENES:
        cache = {}
        for i, r in enumerate(orig):
            if r["scene"] != scene:
                continue
            s, t = r["src_id"], r["tgt_id"]
            key = f"{scene}/{s}/{t}"
            rec = author[key]
            for ix in (s, t):
                if ix not in cache:
                    cache[ix] = load_eval(scene, ix)
            x, y = cache[s], cache[t]
            gt = np.array(rec["gt"])
            pool = rec["one"]
            ps = np.array(pool["after"])
            re, te = transform_errors(ps, gt)
            # Both wrong under ETH and clearly separate from GT.
            bad = ((re >= 15) | (te >= 0.3)) & ((re > 10) | (te > 0.50))
            gt_score = tcd(x, y, gt)
            bad_scores = np.where(bad, pool["tcd"], 0.0)
            best = int(np.argmax(bad_scores))
            score = float(bad_scores[best])
            ratio = score / gt_score
            # Independently validate the nearest-neighbor score of the strongest wrong mode.
            absolute_error = abs(score - tcd(x, y, ps[best])) if bad.any() else None
            m = list(r["methods"].values())
            rows.append(
                dict(
                    key=key,
                    high=(i in high),
                    rho=r["rho_alias"],
                    gt_score=gt_score,
                    alternative=score,
                    ratio=ratio,
                    has_wrong=bool(bad.any()),
                    alt_re=float(re[best]) if bad.any() else None,
                    alt_te=float(te[best]) if bad.any() else None,
                    cpu_gpu_delta=absolute_error,
                    ours=m[7]["ok"],
                    many=m[9]["ok"],
                    rank=m[4]["ok"],
                )
            )
    with (OUT / "geometry_competitors.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    high = np.array([r["high"] for r in rows])
    scores = np.array([r["ratio"] for r in rows])
    rho = np.array([r["rho"] for r in rows])
    delta = np.array([r["cpu_gpu_delta"] for r in rows if r["has_wrong"]])
    out = dict(
        source="Author SC2 Top-1 proposal bank, Day-1 snap and NMS. GT used for scoring only.",
        spearman=float(spearmanr(scores, rho).statistic),
        n_with_alternative=len(delta),
        cpu_gpu_abs_delta_quantiles=np.quantile(delta, [0.5, 0.95, 1]).tolist(),
    )
    for label, mask in (
        ("all", np.ones(len(rows), bool)),
        ("high", high),
        ("other", ~high),
    ):
        v = scores[mask]
        out[label] = {
            "n": len(v),
            "quantiles": np.quantile(v, [0.25, 0.5, 0.75, 0.95, 1]).tolist(),
            "above": {str(th): int((v >= th).sum()) for th in (0.25, 0.5, 0.8, 1.0)},
        }
    for th in (0.25, 0.5, 0.8, 1.0):
        group = [r for r in rows if r["ratio"] >= th]
        if group:
            out[f"above_{th}"] = {
                k: sum(r[k] for r in group) for k in ("ours", "many", "rank", "high")
            }
            out[f"above_{th}"]["paired"] = paired(
                [r["ours"] for r in group], [r["rank"] for r in group]
            )
    write_json("geometry_competitors.json", out)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
