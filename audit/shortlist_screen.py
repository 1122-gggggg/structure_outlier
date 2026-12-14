"""Screen shortlist rules on frozen raw poses without new fitting or refinement.

Every rule receives the same 400-pose bank and a 20-pose budget. Ground truth is
used only after ranking and pose selection. This is a screening experiment, not a
replacement for the final snapping/NMS/verification pipeline.
"""

from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np

from check_original import OUT, SCENES, paired, write_json
from indoor import SCENES as INDOOR, chunks, read_chunk
from indoor_data import labels, registration_error
from indoor_tables import NAME, as_poses
from shortlist_eval import select
from summarize import ok, read_rows

METRICS = ("coverage", "soft_pose", "logdet_pose")
SHOW = ("logdet", "discounted", "soft", "greedy", "rarity", "balance_seed")


def screen_bank(bank, good, seed, indoor=False):
    """Return evaluation flags; neither ranking nor selection reads ``good``."""
    good = np.asarray(good, dtype=bool)
    assert bank.shape == (400, 14) and good.shape == (400,)
    keep = select(bank, int(seed), indoor=indoor)
    keep["all400"] = np.arange(400)
    out = {}
    for method, indices in keep.items():
        assert len(indices) <= (400 if method == "all400" else 20)
        out[method] = {
            "coverage": bool(good[indices].any()),
            "soft_pose": bool(good[indices[np.argmax(bank[indices, 13])]]),
            "logdet_pose": bool(good[indices[np.argmax(bank[indices, 12])]]),
        }
    return out


def group(rows):
    methods = rows[0]["results"]
    out = {"n": len(rows)}
    for metric in METRICS:
        masks = {
            method: np.array([r["results"][method][metric] for r in rows])
            for method in methods
        }
        out[metric] = {
            "success": {method: int(mask.sum()) for method, mask in masks.items()},
            "vs_logdet": {
                method: paired(mask, masks["logdet"])
                for method, mask in masks.items()
                if method != "logdet"
            },
        }
    return out


def analyze(suite):
    subsets = defaultdict(list)
    if suite == "eth":
        archived = read_rows("replay_eth_18271", 713)
        for scene in SCENES:
            with np.load(OUT / f"raw_{scene}.npz", allow_pickle=False) as data:
                for key, bank in zip(data["keys"], data["raw"], strict=True):
                    for version, label in enumerate(("one", "many")):
                        seed = archived[key]["torch_seed"] + version * 100000
                        good = ok(as_poses(bank[version]), archived[key]["gt"], True)
                        result = screen_bank(bank[version], good, seed)
                        subsets[label].append(
                            dict(key=str(key), scene=scene, results=result)
                        )
    else:
        for si, scene in enumerate(INDOOR):
            pairs = labels(scene)[1]
            for path, keys in chunks(suite, si):
                records, banks = read_chunk(path, keys)
                for record, bank, (i, j) in zip(records, banks, keys, strict=True):
                    if j <= i + 1:
                        continue
                    entry = pairs[i, j]
                    for split, info in entry["info"].items():
                        good = (
                            registration_error(as_poses(bank), entry["gt"], info)
                            <= 0.04
                        )
                        result = screen_bank(bank, good, record["meta"]["seed"], True)
                        subsets[split].append(
                            dict(
                                key=f"{NAME[si]}/{i}/{j}",
                                scene=NAME[si],
                                results=result,
                            )
                        )

    expected = dict(one=713, many=713, match=1279, low=1726)
    out = {}
    for label, rows in subsets.items():
        assert len(rows) == expected[label]
        scene_rows = defaultdict(list)
        for row in rows:
            scene_rows[row["scene"]].append(row)
        scenes = {scene: group(items) for scene, items in scene_rows.items()}
        macro = {}
        for metric in METRICS:
            macro[metric] = {
                method: float(
                    np.mean(
                        [
                            scene[metric]["success"][method] / scene["n"]
                            for scene in scenes.values()
                        ]
                    )
                )
                for method in scenes[next(iter(scenes))][metric]["success"]
            }
        out[label] = dict(all=group(rows), scenes=scenes, macro=macro)
        print(f"\n{label} ({len(rows)} pairs)")
        for metric in METRICS:
            print(
                metric,
                {
                    method: round(100 * macro[metric][method], 2)
                    for method in SHOW
                },
                "all400",
                round(100 * macro[metric]["all400"], 2),
            )
    write_json(f"shortlist_screen_{suite}.json", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("eth", "projective", "signed"))
    analyze(parser.parse_args().suite)
