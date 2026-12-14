"""Analyze stored poses only. The user-facing tables always separate scene and pair means."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from itertools import product
import json

import numpy as np

from alias_check import transform_errors
from check_original import paired, write_json
from indoor import OUT, SCENES, chunks, read_chunk, seed_id, identity
from indoor_data import labels, registration_error, validate_downloads
from summarize import score_summary

NAME = ["kitchen", "home1", "home2", "hotel1", "hotel2", "hotel3", "study", "lab"]


def as_poses(bank):
    t = np.broadcast_to(np.eye(4), (len(bank), 4, 4)).copy()
    t[:, :3, :] = bank[:, :12].reshape(-1, 3, 4)
    return t


def competition(rec, gt, info):
    alt = np.array(rec["independent_bank"])
    ok = registration_error(alt, gt, info) <= 0.04
    re, te = transform_errors(alt, gt)
    candidate = (~ok) & ((re >= 15) | (te >= 0.30))
    sc = np.array(rec["diagnostic"]["tcd"])
    hit = np.array(rec["diagnostic"]["supported"])
    assert len(alt) + 1 == len(sc) == len(hit) and (sc >= 0).all()
    good = (hit[1:] >= 6) & (hit[1:] >= 0.5 * hit[0])

    def ratio(flag):
        mask = flag & candidate
        if not mask.any() or sc[0] <= 0 or info[0, 0] <= 0:
            return None
        return float(sc[1:][mask].max() / sc[0])

    return dict(
        alt=ratio(True),
        coherent=ratio(good),
        gt_tcd=float(sc[0]),
        gt_hits=int(hit[0]),
        independent_valid=bool(ok.any()),
        valid_info=bool(info[0, 0] > 0),
    )


def observations(rec, bank, entry, si):
    i, j = rec["pair"]
    assert rec["meta"]["seed"] == seed_id(si, i, j)
    raw = as_poses(bank)
    pre = raw[rec["pre_indices"]]
    snap = np.array(rec["snapped"])
    end = snap[rec["keep"]]
    assert 1 <= len(end) <= len(pre) == len(snap) <= 20
    assert len(set(rec["keep"])) == len(end)
    assert np.allclose(end[:, 3, :], [0, 0, 0, 1])
    s = rec["scores"]
    for rule, values in s.items():
        assert len(values) == len(end) and int(np.argmax(values)) == rec["picks"][rule]
    assert rec["separation"]["index"] == rec["picks"]["full"]
    margin = rec["separation"]["normalized_margin"]
    assert (margin is None) == (len(end) == 1)
    gt = entry["gt"]
    re, te = transform_errors(end, gt)
    re_ok = (re < 15) & (te < 0.3)
    selected = rec["picks"]["full"]
    tcd = np.sort(s["tcd"])[::-1]
    scores = dict(
        margin=margin,
        tcd=float(tcd[0]),
        tcd_gap=float(tcd[0] - tcd[1]) if len(tcd) > 1 else None,
        support=max(s["support"]),
        normalized_tcd=float(tcd[0] / rec["n_eval"]),
    )
    for split, info in entry["info"].items():
        raw_good = registration_error(raw, gt, info) <= 0.04
        snap_good = registration_error(snap, gt, info) <= 0.04
        after = snap_good[rec["keep"]]
        flags = {
            k: bool(after[v]) if v is not None else False
            for k, v in rec["picks"].items()
        }
        flags.update(
            oracle=bool(after.any()),
            pre_oracle=bool(raw_good[rec["pre_indices"]].any()),
            raw_oracle=bool(raw_good.any()),
            snap_oracle=bool(snap_good.any()),
            first=bool(after[0]),
            author=rec["author"] is not None
            and bool(registration_error(rec["author"], gt, info) <= 0.04),
        )
        assert flags["oracle"] or not flags["full"]
        yield dict(
            scene=NAME[si],
            src=j,
            tgt=i,
            split=split,
            shared=len(entry["info"]) == 2,
            nonadjacent=j - i > 1,
            n_end=len(end),
            n_pre=len(pre),
            n_src=rec["n_src"],
            n_tgt=rec["n_tgt"],
            re=float(re[selected]),
            te=float(te[selected]),
            re_ok=bool(re_ok[selected]),
            winner=selected,
            fs_abstain=rec["picks"]["fs"] is None,
            author_abstain=rec["author"] is None,
            confidence=scores,
            success=flags,
            **competition(rec, gt, info),
        )


def group(rows):
    if not rows:
        return dict(n=0)
    masks = {k: np.array([r["success"][k] for r in rows]) for k in rows[0]["success"]}
    prec = count = int(masks["oracle"].sum())
    full = masks["full"]
    return dict(
        n=len(rows),
        n_scenes=len(set(r["scene"] for r in rows)),
        n_eligible=count,
        success={k: int(v.sum()) for k, v in masks.items()},
        rr={k: float(v.mean()) for k, v in masks.items()},
        given_reachable={
            k: int(v.sum()) / prec if prec else None
            for k, v in masks.items()
            if k not in ("author", "raw_oracle", "pre_oracle", "snap_oracle")
        },
        full_vs={k: paired(full, v) for k, v in masks.items() if k != "full"},
        num_singletons=sum(r["n_end"] == 1 for r in rows),
        num_missing_geometry=sum(r["alt"] is None for r in rows),
        missing_info=sum(not r["valid_info"] for r in rows),
        alt_counts={
            k: sum(r[k] is not None and r[k] >= a for r in rows)
            for k, a in (("alt", 0.8), ("coherent", 0.8))
        },
        n_zero_fitness_fs=sum(r["fs_abstain"] for r in rows),
        n_zero_fitness_author=sum(r["author_abstain"] for r in rows),
        re_te_success=sum(r["re_ok"] for r in rows),
    )


def scene_analysis(rows):
    scenes = {s: group([r for r in rows if r["scene"] == s]) for s in NAME}
    assert all(g["n"] > 0 for g in scenes.values())
    scores = {
        m: np.array([g["rr"][m] for g in scenes.values()])
        for m in scenes[NAME[0]]["rr"]
    }
    # Paired exploratory summaries, not a claim of independent scene sampling.
    samples = np.random.default_rng(914).integers(0, 8, (10000, 8))
    signs = np.array(list(product((-1, 1), repeat=8)))
    paired_stats = {}
    for key, v in scores.items():
        d = scores["full"] - v
        leave = (d.sum() - d) / 7
        paired_stats[key] = dict(
            scene_signs=[int(x) for x in np.sign(d)],
            delta_pp=float(d.mean() * 100),
            percentile95_scene_bootstrap_pp=(
                np.quantile(d[samples].mean(1), [0.025, 0.975]) * 100
            ).tolist(),
            leave_one_range_pp=[float(100 * leave.min()), float(100 * leave.max())],
            exact_signflip_reference_p=float(
                (np.abs((signs * d).mean(1)) >= abs(d.mean()) - 1e-12).mean()
            ),
        )
    return dict(
        scenes=scenes,
        macro={k: float(v.mean()) for k, v in scores.items()},
        full_vs=paired_stats,
    )


def confidence(rows):
    valid = [r for r in rows if r["valid_info"] and r["n_end"] >= 2]
    return dict(
        n_evaluated=len(valid),
        n_total=len(rows),
        rankings={
            key: score_summary(
                [(r["success"]["full"], r["confidence"][key]) for r in valid]
            )
            for key in rows[0]["confidence"]
        }
        if len(valid) >= 2
        else {},
    )


def summarize(rows):
    out = {}
    for split in ("match", "low", "low_unique"):
        all_rows = [
            r
            for r in rows
            if r["split"] == split
            or (split == "low_unique" and r["split"] == "low" and not r["shared"])
        ]
        keep = [r for r in all_rows if r["nonadjacent"]]
        valid = [r for r in keep if r["valid_info"]]
        assert (len(keep), len(all_rows)) == {
            "match": (1279, 1623),
            "low": (1726, 1781),
            "low_unique": (1630, 1681),
        }[split]
        c = scene_analysis(keep)
        missing = group(valid)
        subsets = {}
        for k in ("alt", "coherent"):
            for th in (0.8, 1.0):
                selected = [r for r in valid if r[k] is not None and r[k] >= th]
                subsets[f"{k}_{th}"] = dict(
                    **group(selected),
                    scene_n=dict(Counter(r["scene"] for r in selected)),
                    confidence=confidence(selected) if len(selected) > 1 else {},
                )
        out[split] = dict(
            **c,
            micro=group(keep),
            confidence=confidence(keep),
            valid_info=missing,
            macro_valid_info=scene_analysis(valid)["macro"],
            including_adjacent=group(all_rows),
            macro_including_adjacent=scene_analysis(all_rows)["macro"],
            subsets=subsets,
        )
        print(split, "macro", {k: round(100 * v, 2) for k, v in c["macro"].items()})
        print("micro", out[split]["micro"]["success"])
        print(
            "hard",
            [(k, v["n"], v.get("success", {}).get("full")) for k, v in subsets.items()],
        )
    return out


def save(frontend, rows):
    out = summarize(rows)
    write_json(f"indoor_{frontend}_summary.json", out)
    records = []
    for r in rows:
        row = {k: v for k, v in r.items() if k not in ("success", "confidence")}
        row.update({"success_" + k: int(v) for k, v in r["success"].items()})
        row.update({"score_" + k: v for k, v in r["confidence"].items()})
        records.append(row)
    with (OUT / f"indoor_{frontend}_pairs.csv").open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("frontend", choices=("projective", "signed"))
    p.add_argument(
        "--check-first",
        action="store_true",
        help="Validate the first chunk without reporting performance",
    )
    a = p.parse_args()
    validate_downloads()
    meta = OUT / f"indoor_{a.frontend}" / "identity.json"
    assert json.loads(meta.read_text()) == identity(a.frontend)
    rows = []
    for si, scene in enumerate(SCENES):
        pairs = labels(scene)[1]
        for path, keys in chunks(a.frontend, si):
            recs, raw = read_chunk(path, keys)
            for r, bank, key in zip(recs, raw, keys, strict=True):
                rows.extend(observations(r, bank, pairs[key], si))
            if a.check_first:
                print("Checked", len(keys), "unique pairs")
                return
    assert (
        len({(r["scene"], r["src"], r["tgt"], r["split"]) for r in rows})
        == len(rows)
        == 3404
    )
    save(a.frontend, rows)


if __name__ == "__main__":
    main()
