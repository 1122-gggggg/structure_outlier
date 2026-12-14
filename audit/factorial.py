"""Post-hoc factorial on frozen final pools. Exploratory, NOT part of INDOOR_PROTOCOL v1.

Separates the two ingredients of the static score
    sum_i (S_i - lam * C_i) / (1 + gam * sum_j K_ij^2)
by scoring every (lam, gam) on the exact poses stored by the main runs. No pose is
generated or refined. (0.8, 2) must reproduce the archived static_rarity winner.
lam and gam are only "chosen" through leave-one-scene-out, never on the test scene.
"""

from __future__ import annotations

import argparse
import time
from zipfile import ZipFile

import numpy as np
import torch

from check_original import paired, write_json
from controlled import cases, synthetic_inputs
from indoor import OUTPUT, SCENES, VOXEL, TAU, chunks, prepare, read_chunk
from indoor_data import labels, read_ply, registration_error
from replay import dg
from src import registration_v2 as v2
from summarize import ok, read_rows

LAM = (0.0, 0.4, 0.8, 1.2, 1.6, 2.4)
GAM = (0.0, 0.5, 2.0, 8.0, 1e4)
BASE = (0.8, 2.0)
FACTORS = dict(support=(0.0, 0.0), rarity_only=(0.0, 2.0), penalty_only=(0.8, 0.0), both=BASE)
GRID = [(a, b) for a in LAM for b in GAM]


@torch.no_grad()
def grid_scores(poses, src, tgt, tau, voxel):
    """Return len(GRID) by K scores. Same directional evidence as registration_v2.verify."""
    sigma = v2.bandwidth(src["f_eval_si"], tgt["f_eval_si"])
    out = torch.zeros(len(GRID), len(poses), device=poses.device)
    for a, b, inv in ((src, tgt, False), (tgt, src, True)):
        K, _ = dg.compute_self_similarity_kernel(a["f_eval_si"], a["n_eval_of"], sigma_f=sigma)
        S, C, *_ = dg._compute_directional_scores_and_contradictions(
            poses, a["pts_eval"], a["n_eval_of"], b["pts_eval"], b["n_eval_of"],
            b["kappa_int"], tau, voxel, invert_poses=inv,
        )
        rep = K.square().sum(1)
        for g, (lam, gam) in enumerate(GRID):
            out[g] += ((S - lam * C) / (1 + gam * rep)).sum(1)
    return out.cpu().numpy()


def indoor(frontend):
    rows, mismatch = [], 0
    for si, sc in enumerate(SCENES):
        pairs = labels(sc)[1]
        with ZipFile(OUTPUT / f"{sc}.zip") as z:
            scans = {}

            def scan(k):
                if k not in scans:
                    scans[k] = prepare(read_ply(z, sc, k), 350000 + 1000 * si + k, frontend)
                return scans[k]

            for path, keys in chunks(frontend, si):
                recs, _ = read_chunk(path, keys)
                for rec, (i, j) in zip(recs, keys, strict=True):
                    if j - i <= 1:
                        continue
                    end = np.asarray(rec["snapped"])[rec["keep"]]
                    s = grid_scores(
                        torch.as_tensor(end, dtype=torch.float32, device="cuda"),
                        scan(j), scan(i), TAU, VOXEL,
                    )
                    pick = s.argmax(1)
                    mismatch += int(pick[GRID.index(BASE)] != rec["picks"]["static_rarity"])
                    for split, info in pairs[i, j]["info"].items():
                        good = registration_error(end, pairs[i, j]["gt"], info) <= 0.04
                        rows.append(dict(scene=si, split=split, good=good[pick].tolist(),
                                         tcd=bool(good[rec["picks"]["tcd"]]),
                                         oracle=bool(good.any())))
        torch.cuda.empty_cache()
        print(frontend, sc, len(rows), "mismatch", mismatch, flush=True)
    out = dict(grid=GRID, mismatch=mismatch)
    for split, n in (("match", 1279), ("low", 1726)):
        r = [x for x in rows if x["split"] == split]
        assert len(r) == n
        good = np.array([x["good"] for x in r])
        scene = np.array([x["scene"] for x in r])
        per = np.stack([good[scene == s].mean(0) for s in range(len(SCENES))])
        # Leave one scene out: tune on seven, report on the eighth.
        loso = [int(np.delete(per, s, 0).mean(0).argmax()) for s in range(len(SCENES))]
        ix = {k: GRID.index(v) for k, v in FACTORS.items()}
        out[split] = dict(
            macro={k: float(per[:, i].mean()) for k, i in ix.items()},
            micro={k: int(good[:, i].sum()) for k, i in ix.items()},
            scene_diff_pp={
                f"both_minus_{k}": (100 * (per[:, ix["both"]] - per[:, ix[k]])).round(2).tolist()
                for k in ("rarity_only", "penalty_only", "support")
            },
            paired={k: paired(good[:, ix["both"]], good[:, i]) for k, i in ix.items() if k != "both"},
            interaction_pp=float(100 * (per[:, ix["both"]] - per[:, ix["rarity_only"]]
                                        - per[:, ix["penalty_only"]] + per[:, ix["support"]]).mean()),
            grid_macro=per.mean(0).tolist(),
            loso_macro=float(np.mean([per[s, g] for s, g in enumerate(loso)])),
            loso_choice=[GRID[g] for g in loso],
        )
        o = out[split]
        print(split, {k: round(100 * v, 2) for k, v in o["macro"].items()}, o["micro"],
              "interaction", round(o["interaction_pp"], 2),
              "LOSO", round(100 * o["loso_macro"], 2), o["loso_choice"])
        print(np.round(100 * np.array(o["grid_macro"]).reshape(len(LAM), len(GAM)), 1))
    return out


def synthetic():
    out = {}
    for suite, n in (("ablate", 200), ("paired", 220), ("anchor", 300)):
        table = read_rows(suite, n)
        tally = {}
        for key, (x, y, _, ox, oy), _, sign_free, _ in cases(suite, 50):
            r = table[key]
            src, tgt = synthetic_inputs(x, y, ox, oy, sign_free)
            end = np.asarray(r["after"], np.float32)
            s = grid_scores(torch.as_tensor(end, device="cuda"), src, tgt, 0.14, 0.12)
            good = ok(end, r["gt"])
            pick = s.argmax(1)
            g = tally.setdefault(f"{suite}/{key.split('/')[0]}", dict(n=0, mismatch=0, oracle=0, **{k: 0 for k in FACTORS}))
            g["n"] += 1
            g["oracle"] += int(good.any())
            g["mismatch"] += int(pick[GRID.index(BASE)] != r["picks"]["static_rarity"])
            for k, v in FACTORS.items():
                g[k] += int(good[pick[GRID.index(v)]])
        out.update(tally)
    for k, v in out.items():
        print(k, v)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=("projective", "signed", "synthetic"))
    a = p.parse_args()
    t = time.monotonic()
    write_json(f"factorial_{a.suite}.json", synthetic() if a.suite == "synthetic" else indoor(a.suite))
    print("seconds", round(time.monotonic() - t, 1))
