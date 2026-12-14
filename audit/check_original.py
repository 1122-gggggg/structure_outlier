"""Recompute Day-1 tables and paired comparisons independently from archived inputs (CPU)."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "audit/out"
SCENES = ["gazebo_summer", "gazebo_winter", "wood_autmn", "wood_summer"]


def write_json(name, obj):
    (OUT / name).write_text(
        json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    )


def auc(y, score):
    """Mann–Whitney probability, with tied scores split 50:50."""
    y = np.asarray(y, bool)
    assert np.isfinite(score).all() and len(y) == len(score)
    p = int(y.sum())
    if p == 0 or p == len(y):
        return None
    return float((rankdata(score)[y].sum() - p * (p + 1) / 2) / (p * (len(y) - p)))


def paired(first, second):
    a, b = np.asarray(first, bool), np.asarray(second, bool)
    assert a.shape == b.shape and a.size > 0
    w, losses = int((a & ~b).sum()), int((~a & b).sum())
    return dict(
        n=len(a),
        both=int((a & b).sum()),
        win=w,
        loss=losses,
        neither=int((~a & ~b).sum()),
        delta_pp=100 * (w - losses) / len(a),
        pair_iid_exact_p=float(binomtest(w, w + losses).pvalue) if w + losses else 1.0,
    )


def check_inputs():
    manifest = []
    overlaps, truth, stats = {}, {}, {}
    for scene in SCENES:
        path = ROOT / "data/ETH" / scene
        for f in sorted(path.rglob("*")):
            if f.is_file():
                manifest.append(
                    f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(ROOT)}"
                )
        lines = (path / "icpList.txt").read_text().splitlines()[1:]
        global_t = {
            int(re.search(r"Hokuyo_(\d+)", s)[1]): np.array(
                s.split(",")[1:], float
            ).reshape(4, 4)
            for s in lines
        }
        ov = np.loadtxt(path / "overlapMatrix.csv", delimiter=",")
        assert (
            len(global_t)
            == len(lines)
            == len(ov)
            == len(list(path.glob("Hokuyo_*.ply")))
        )
        assert not set(range(len(ov))) ^ set(global_t)
        n_dup, n_scans = [], len(ov)
        for i in global_t:
            key = np.loadtxt(
                path / f"01_Keypoints/Hokuyo_{i}_Keypoints.txt", dtype=np.int64
            )
            with (path / f"Hokuyo_{i}.ply").open("rb") as f:
                header = f.read(1024).split(b"end_header\n", 1)[0].decode("ascii")
                n_vertex = int(re.search(r"element vertex (\d+)", header)[1])
                assert "binary_little_endian" in header
                assert re.findall(r"property float (\w+)", header) == ["x", "y", "z"]
                assert len(key) == 5000 and min(key) >= 0 and max(key) < n_vertex
                f.seek(len(header) + len(b"end_header\n"))
                xyz = np.fromfile(f, dtype="<f4", count=3 * n_vertex).reshape(
                    n_vertex, 3
                )
                assert np.isfinite(xyz).all()
                ref = path / f"01_Keypoints/Hokuyo_{i}_Keypoint_Coordinates.txt"
                if ref.exists():
                    ref_xyz = np.loadtxt(ref, delimiter=",")
                    ref_err = np.linalg.norm(xyz[key] - ref_xyz, axis=1)
                    print(
                        "Coordinate sidecar",
                        ref.name,
                        ref_xyz.shape,
                        np.quantile(ref_err, [0, 0.5, 0.99, 1]),
                    )
            n_dup.append(len(key) - len(np.unique(key)))
        blocks = (path / "gt.log").read_text().strip().splitlines()
        assert len(blocks) % 5 == 0
        log_pairs = set()
        disagreement = []
        for j in range(0, len(blocks), 5):
            tgt, src, n = map(int, blocks[j].split())
            assert tgt < src and n == n_scans and (tgt, src) not in log_pairs
            log_pairs.add((tgt, src))
            T = np.loadtxt(blocks[j + 1 : j + 5])
            T_ref = np.linalg.solve(global_t[tgt], global_t[src])
            disagreement.append(abs(T_ref - T).max())
            name = f"{scene}/{src}/{tgt}"
            truth[name] = T
            overlaps[name] = min(ov[src, tgt], ov[tgt, src])
        assert log_pairs == set(
            zip(*np.where(np.triu(np.minimum(ov, ov.T), 1) > 0.3), strict=True)
        )
        assert max(disagreement) < 1e-8
        stats[scene] = dict(
            scans=n_scans,
            pairs=len(log_pairs),
            max_abs_transform_delta=float(max(disagreement)),
            duplicate_index_entries=sum(n_dup),
            scans_with_duplicates=sum(i > 0 for i in n_dup),
            most_duplicates=max(n_dup),
            min_bidirectional_overlap=float(
                min(overlaps[k] for k in overlaps if k.split("/")[0] == scene)
            ),
        )
    (OUT / "data.sha256").write_text("\n".join(manifest) + "\n")
    return stats, truth, overlaps


def reweight(records, delta):
    """Within-scene node multiplier sensitivity. Not an independent sample of scenes."""
    rng = np.random.default_rng(13104)
    sampled = np.zeros(5000)
    leave_out = {}
    for scene in SCENES:
        ix = np.array([r["scene"] == scene for r in records])
        s, t = np.array([[r["src_id"], r["tgt_id"]] for r in records])[ix].T
        w = rng.exponential(size=(len(sampled), 1 + max(s.max(), t.max())))
        wt = w[:, s] * w[:, t]
        sampled += (wt @ delta[ix]) / wt.sum(1) * ix.mean()
        leave_out[scene] = float(100 * delta[~ix].mean())
    return {
        "omit_scene_pp": leave_out,
        "scan_weight_sensitivity_2.5_97.5": np.quantile(
            100 * sampled, [0.025, 0.975]
        ).tolist(),
    }


def raw_tables(d, truth, overlaps):
    r = d["records"]
    names = [f"{v['scene']}/{v['src_id']}/{v['tgt_id']}" for v in r]
    assert len(names) == len(set(names)) == len(truth) == 713 and set(names) == set(
        truth
    )
    ov = np.array([overlaps[k] for k in names])
    scene = np.array([v["scene"] for v in r])
    ratio = np.array([v["rho_alias"] for v in r])
    ident = np.array([v["ident"] for v in r])
    assert np.isfinite(ratio).all() and np.isfinite(ident).all()
    high = np.zeros(len(r), bool)
    high[np.argsort(-ratio, kind="stable")[: len(r) // 4]] = True
    assert ratio[high].min() > ratio[~high].max()
    sets = {sc: scene == sc for sc in SCENES}
    sets.update(
        Forest_240=np.isin(scene, SCENES[2:]),
        HighAlias_Top25=high,
        Overall_713=np.ones(len(r), bool),
    )
    ms = list(d["table"])
    assert len(ms) == 11 and all(set(v["methods"]) == set(ms) for v in r)
    ok = np.array([[v["methods"][m]["ok"] for v in r] for m in ms])
    re_deg, te_m, times = np.array(
        [
            [[v["methods"][m][key] for v in r] for m in ms]
            for key in ("re", "te", "time_ms")
        ]
    )
    assert np.isfinite([re_deg, te_m, times]).all() and np.all(
        np.minimum(re_deg, te_m) >= 0
    )
    assert np.all(re_deg <= 180) and np.all(times > 0)
    mismatch = np.argwhere(ok != ((re_deg < 15) & (te_m < 0.3))).tolist()
    # The archived oracle's witness minimizes RE+10*TE. That need not
    # be a witness of the success flag, which uses an existential test.
    assert all(i == 10 for i, j in mismatch)
    recomputed = {}
    for i, m in enumerate(ms):
        row = {s: round(float(100 * ok[i, ii].mean()), 2) for s, ii in sets.items()}
        row["Mean_ms"] = round(float(times[i].mean()), 1)
        assert row == d["table"][m], (m, row, d["table"][m])
        recomputed[m] = dict(
            total=int(ok[i].sum()),
            scene_macro_pct=float(
                np.mean([100 * ok[i, sets[sc]].mean() for sc in SCENES])
            ),
            median_re_te_all=[float(np.median(v[i])) for v in (re_deg, te_m)],
            at_5deg_10cm=int(((re_deg[i] < 5) & (te_m[i] < 0.1)).sum())
            if i != 10
            else None,
            at_5deg_25cm=int(((re_deg[i] < 5) & (te_m[i] < 0.25)).sum())
            if i != 10
            else None,
            at_15deg_30cm_inclusive=int(((re_deg[i] <= 15) & (te_m[i] <= 0.3)).sum())
            if i != 10
            else None,
            table=row,
        )
    assert round(auc(ok[7], ident), 4) == d["identifiability_auroc"]
    assert round(float(ratio[high].min()), 4) == d["alias_rho_threshold"]
    assert int(high.sum()) == d["n_alias_top25"]
    pairs = {}
    for i, j in [(7, 5), (7, 10), (7, 4), (6, 2), (7, 8), (9, 7), (9, 4)]:
        p = {s: paired(ok[i, ii], ok[j, ii]) for s, ii in sets.items()}
        p["identical_re_te"] = int(
            ((re_deg[i] == re_deg[j]) & (te_m[i] == te_m[j])).sum()
        )
        p.update(reweight(r, ok[i].astype(float) - ok[j]))
        pairs[f"{ms[i]} vs {ms[j]}"] = p
    subsets = {}
    for s, ii in (("high", high), ("other", ~high)):
        subsets[s] = dict(
            n=int(ii.sum()),
            scenes=dict(Counter(scene[ii].tolist())),
            median_min_overlap=float(np.median(ov[ii])),
            alias_median=float(np.median(ratio[ii])),
            alias_auc=auc(ok[7, ii], ident[ii]),
        )
    return dict(
        tables=recomputed,
        paired=pairs,
        subsets=subsets,
        alias_threshold=float(min(ratio[high])),
        rho_overlap_spearman=float(spearmanr(ratio, ov).statistic),
        flag_error_disagreement=mismatch,
        score_auc=auc(ok[7], ident),
        score_eq1=int((ident == 1).sum()),
        score_by_scene={s: auc(ok[7, ii], ident[ii]) for s, ii in sets.items()},
        time_mhop_plus_mac_ms=float((times[3] + times[4]).mean()),
        no_winner_below_0=int((ident < 0).sum()),
    )


def check_report(d, syn):
    tables = [[], [], []]
    for line in (ROOT / "results/DAY1_MVP_REPORT.md").read_text().splitlines():
        if not line.startswith("|") or "%" not in line:
            continue
        fields = line.split("|")[2:-1]
        row = [float(f.strip(" *%")) for f in fields]
        index = 2 if len(row) == 8 else int(len(tables[0]) >= 8)
        tables[index].append(row)
    for i, sc in enumerate(syn.values()):
        assert list(sc) == ["2", "4", "6", "8", "12"]
        assert np.array_equal(
            np.array([list(c.values()) for c in sc.values()]).T, tables[i]
        )
    assert np.array_equal(
        [list(row.values()) for row in d["table"].values()], tables[2]
    )
    return [int(np.size(t)) for t in tables]


def main():
    OUT.mkdir(exist_ok=True)
    stats, truth, overlaps = check_inputs()
    d = json.loads((ROOT / "results/eth_results.json").read_text())
    syn = json.loads((ROOT / "results/synthetic_phase_transition.json").read_text())
    res = raw_tables(d, truth, overlaps)
    res.update(input_checks=stats, report_cells_matched_A_B_ETH=check_report(d, syn))
    write_json("original_checks.json", res)
    print(stats, res["subsets"], res["score_auc"], res["report_cells_matched_A_B_ETH"])
    for label, p in res["paired"].items():
        print(label, p["Overall_713"], p["scan_weight_sensitivity_2.5_97.5"])


if __name__ == "__main__":
    main()
