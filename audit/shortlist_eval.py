"""Budget and coordinate sensitivity on saved 400-pose banks. No new model fitting."""

from __future__ import annotations
import argparse
from collections import defaultdict
import numpy as np

from check_original import OUT, SCENES, paired, write_json
from indoor_tables import as_poses, NAME
from indoor_data import registration_error, labels
from indoor import SCENES as INDOOR, chunks, read_chunk
from summarize import ok, read_rows
from src.shortlist import choose, rankings


def select(bank, seed, indoor=False):
    p = as_poses(bank)
    d = bank[:, 12].astype(float)
    w = bank[:, 13].astype(float)
    orders = dict(rankings(d, w, seed))
    keep = {
        m: choose(p, ind)
        for m, ind in orders.items()
        if not (indoor and m.startswith("subset_"))
    }
    # The same physical motion with source coordinates x' = x - a has t' = t + R a.
    q = p.copy()
    q[:, :3, 3] += 10 * p[:, :3, 0]
    keep["shift_origin_10"] = choose(q, orders["logdet"])
    return keep


def evaluate(keys, good, keep):
    r = {
        m: int(np.argmax(good[v])) + 1 if good[v].any() else 0 for m, v in keep.items()
    }
    r["any"] = int(good.any())
    return dict(key=keys, ranks=r)


def group(rows):
    masks = {k: np.array([r["ranks"][k] > 0 for r in rows]) for k in rows[0]["ranks"]}
    n = len(rows)
    data = {m: int(v.sum()) for m, v in masks.items()}
    out = dict(
        n=n,
        success=data,
        vs_logdet={
            k: paired(v, masks["logdet"]) for k, v in masks.items() if k != "logdet"
        },
    )
    if "subset_0" in data:
        v = [data[f"subset_{i}"] for i in range(10)]
        out["subset_range_mean"] = [min(v), sum(v) / len(v), max(v)]
    return out


def analyze(suite):
    subsets = defaultdict(list)
    if suite == "eth":
        arc = read_rows("replay_eth_18271", 713)
        for scene in SCENES:
            with np.load(OUT / f"raw_{scene}.npz", allow_pickle=False) as dat:
                for k, arr in zip(dat["keys"], dat["raw"], strict=True):
                    for v, lab in enumerate(["one", "many"]):
                        init = arc[k]["torch_seed"] + v * 100000
                        keep = select(arr[v], init)
                        good = ok(as_poses(arr[v]), arc[k]["gt"], True)
                        subsets[lab].append(evaluate(str(k), good, keep))
    else:
        for si, scene in enumerate(INDOOR):
            pairs = labels(scene)[1]
            for path, keys in chunks(suite, si):
                recs, banks = read_chunk(path, keys)
                for r, bank, (i, j) in zip(recs, banks, keys, strict=True):
                    if j <= i + 1:
                        continue
                    keep = select(bank, r["meta"]["seed"], indoor=True)
                    entry = pairs[i, j]
                    for split, info in entry["info"].items():
                        success = (
                            registration_error(as_poses(bank), entry["gt"], info)
                            <= 0.04
                        )
                        subsets[split].append(
                            evaluate(f"{NAME[si]}/{i}/{j}", success, keep)
                        )
    out = {}
    for lab, rows in subsets.items():
        assert len(rows) == dict(one=713, many=713, match=1279, low=1726)[lab]
        scene_rows = defaultdict(list)
        for r in rows:
            scene_rows[r["key"].split("/")[0]].append(r)
        scenes = {sc: group(rs) for sc, rs in scene_rows.items()}
        out[lab] = dict(
            all=group(rows),
            scenes=scenes,
            macro={
                k: float(
                    np.mean([sc["success"][k] / sc["n"] for sc in scenes.values()])
                )
                for k in scenes[next(iter(scenes))]["success"]
            },
        )
        print(lab, out[lab]["all"]["success"], flush=True)
        print(
            "vs logdet",
            [
                (k, r["win"], r["loss"])
                for k, r in out[lab]["all"]["vs_logdet"].items()
                if not k.startswith("subset")
            ],
        )
    write_json(f"shortlist_{suite}.json", out)
    write_json(f"shortlist_{suite}_ranks.json", subsets)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=["eth", "projective", "signed"])
    analyze(p.parse_args().suite)
