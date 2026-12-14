"""Independent evaluation of saved poses, paired comparisons and ambiguity controls."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest

from alias_check import transform_errors
from check_original import OUT, ROOT, SCENES, auc, paired, write_json


def read_rows(name, count):
    rows = [
        json.loads(line) for line in (OUT / f"{name}.jsonl").read_text().splitlines()
    ]
    assert len(rows) == count, (name, len(rows), count)
    result = {r["key"]: r for r in rows}
    assert len(result) == len(rows)
    return result


def ok(p, gt, eth=False):
    re, te = transform_errors(p, gt)
    assert np.isfinite(re).all() and np.isfinite(te).all()
    return (re < 15) & (te < 0.3) if eth else (re < 5) & (te < 0.25)


def indicators(pool, gt, eth=False):
    good = ok(pool["after"], gt, eth)
    assert 1 <= len(good) <= 16 and len(good) == len(pool["tcd"])
    positions = (
        pool["picks"]
        if "picks" in pool
        else dict(full=pool["winner"], first=0, tcd=int(np.argmax(pool["tcd"])))
    )
    if "support" in pool:
        positions.update(
            support=int(np.argmax(pool["support"])),
            mean=int(np.argmax(pool["mean"])),
            net=int(
                np.argmax(np.array(pool["support"]) - 0.8 * np.array(pool["penalty"]))
            ),
        )
    elif "picks" not in pool and "before" in pool:
        assert len(good) == 1
        positions.update(support=0, mean=0, net=0)
    result = {name: bool(good[i]) for name, i in positions.items()}
    result["oracle"] = bool(good.any())
    if "before" in pool:
        assert 1 <= len(pool["before"]) <= 20
        before = ok(pool["before"], gt, eth)
        result["pre_oracle"] = bool(before.any())
        result["pre_first"] = bool(before[0])
    if "direct" in pool:
        for key in ("direct", "direct_snap"):
            result[key] = bool(ok(pool[key], gt, eth))
    assert not result["full"] or result["oracle"]
    return result


def score_summary(rows):
    # Rows are (binary success, score), in deterministic input order.
    y = np.array([v[0] for v in rows], dtype=bool)
    s = np.array([v[1] for v in rows])
    order = np.argsort(-s, kind="stable")
    errors = np.cumsum(~y[order])
    out = {
        "auc": auc(y, s),
        "aurc": float(np.mean(errors / np.arange(1, len(rows) + 1))),
        "n": len(rows),
        "success": int(y.sum()),
        "median": float(np.median(s)),
        "error_median": float(np.median(s[~y])) if not y.all() else None,
        "correct_median": float(np.median(s[y])) if y.any() else None,
    }
    for frac in (0.5, 0.8, 0.9, 0.95):
        n = int(frac * len(rows))
        out[f"top_{frac}"] = dict(
            accepted=n, wrong=int(errors[n - 1]), risk=float(errors[n - 1] / n)
        )
    return out


def bank_stats(entries, eth):
    rows = [indicators(p, g, eth) for p, g in entries]
    masks = {m: np.array([r[m] for r in rows]) for m in rows[0]}
    after = [len(p["after"]) for p, g in entries]
    out = dict(
        n=len(rows),
        success={m: int(v.sum()) for m, v in masks.items()},
        counts_after=dict(
            min=min(after),
            max=max(after),
            median=float(np.median(after)),
            singleton=after.count(1),
        ),
        full_vs={m: paired(masks["full"], v) for m, v in masks.items() if m != "full"},
    )
    if "pre_oracle" in masks:
        out["snap_plus_nms_vs_pre"] = paired(masks["oracle"], masks["pre_oracle"])
    scores = {"margin": [], "max_tcd": [], "winner_tcd": [], "tcd_gap": []}
    for (pool, gt), row in zip(entries, rows, strict=True):
        y = row["full"]
        scores["margin"].append((y, pool["id"]))
        values = np.sort(pool["tcd"])
        winner = pool["winner"] if "winner" in pool else pool["picks"]["full"]
        scores["max_tcd"].append((y, float(values[-1])))
        scores["winner_tcd"].append((y, pool["tcd"][winner]))
        gap = values[-1] - (values[-2] if len(values) > 1 else 0)
        scores["tcd_gap"].append((y, float(gap)))
    out["confidence"] = {k: score_summary(v) for k, v in scores.items()}
    return out


def select_rows(records, group):
    return [r for k, r in records.items() if k.startswith(group + "/")]


def same_label_keys(rows1, rows2):
    assert set(rows1) == set(rows2)
    assert all(np.array_equal(rows1[k]["gt"], rows2[k]["gt"]) for k in rows1)


def original(suite):
    real = suite == "eth"
    replay = read_rows(f"replay_{suite}_18271", 713 if real else 200)
    out = {}
    if real:
        raw = json.loads((ROOT / "results/eth_results.json").read_text())
        archive = {
            f"{r['scene']}/{r['src_id']}/{r['tgt_id']}": r for r in raw["records"]
        }
        assert set(replay) == set(archive)
        for k, r in replay.items():
            for m, T in r["poses"].items():
                re, te = transform_errors(T, r["gt"])
                assert (
                    abs(re - r["methods"][m]["re"]) < 1e-5
                    and abs(te - r["methods"][m]["te"]) < 1e-5
                )
                assert bool(ok(T, r["gt"], True)) == r["methods"][m]["ok"]
            assert np.array_equal(
                r["poses"]["Ours (Origin-Free)"], r["one"]["after"][r["one"]["winner"]]
            )
            assert np.array_equal(
                r["poses"]["Ours+Stage0 (Origin-Free, Top-k)"],
                r["many"]["after"][r["many"]["winner"]],
            )
            assert r["methods"]["Oracle@20 (Top-1 Submod)"]["ok"] == bool(
                ok(r["one"]["after"], r["gt"], True).any()
            )
        out["replay_vs_archived"] = {
            m: paired(
                [replay[k]["methods"][m]["ok"] for k in archive],
                [v["methods"][m]["ok"] for v in archive.values()],
            )
            for m in raw["table"]
        }
        out["alias_recomputed_max_error"] = max(
            abs(r["rho_alias"] - archive[k]["rho_alias"]) for k, r in replay.items()
        )
        out["sc_local_oracle"] = sum(
            bool(ok(r["sc_after"], r["gt"], True).any()) for r in replay.values()
        )
        out["correspondences"] = {}
        for name in ("one", "many"):
            out["correspondences"][name] = {
                f: np.quantile(
                    [r[name][f] for r in replay.values()], [0, 0.1, 0.5, 0.9, 1]
                ).tolist()
                for f in ("n_corr", "inliers", "sources_inlier")
            }
        added = np.array(
            [
                r["many"]["sources_inlier"] - r["one"]["sources_inlier"]
                for r in replay.values()
            ]
        )
        wins = np.array(
            [
                r["methods"]["Ours+Stage0 (Origin-Free, Top-k)"]["ok"]
                and not r["methods"]["Ours (Origin-Free)"]["ok"]
                for r in replay.values()
            ]
        )
        out["source_difference"] = {
            "extra_inlier_any": int((added > 0).sum()),
            "wins": int(wins.sum()),
            "wins_with_extra": int((wins & (added > 0)).sum()),
            "wins_with_less_than_three_before": sum(
                bool(w and r["one"]["sources_inlier"] < 3)
                for w, r in zip(wins, replay.values(), strict=True)
            ),
        }
        groups = {
            "all": list(replay.values()),
            **{s: select_rows(replay, s) for s in SCENES},
        }
    else:
        syn = json.loads((ROOT / "results/synthetic_phase_transition.json").read_text())
        out["replay_vs_archived"] = {}
        groups = {}
        for scen, table in zip("AB", syn.values(), strict=True):
            groups[scen] = select_rows(replay, scen)
            for m, methods in table.items():
                key = f"{scen}/{m}"
                group = select_rows(replay, key)
                groups[key] = group
                assert len(group) == 20
                out["replay_vs_archived"][key] = {
                    name: sum(r["original"][name] for r in group) - round(rate / 5)
                    for name, rate in methods.items()
                }
                for r in group:
                    for method, col in (
                        ("one", "Ours (Origin-Free, Top-1)"),
                        ("many", "Ours+Stage0 (Origin-Free, Top-k)"),
                    ):
                        assert (
                            indicators(r[method], r["gt"])["full"] == r["original"][col]
                        )
                    assert (
                        indicators(r["one"], r["gt"])["oracle"]
                        == r["original"]["Oracle@20 (Top-1 Submod)"]
                    )
    for label, rows in groups.items():
        out[label] = {
            name: bank_stats([(r[name], r["gt"]) for r in rows], real)
            for name in ("one", "many")
        }
        if not real:
            out[label]["original_totals"] = {
                m: sum(v["original"][m] for v in rows) for m in rows[0]["original"]
            }
    write_json(f"replay_{suite}_summary.json", out)
    print(suite, "replay", out["replay_vs_archived"])
    for group in ["all"] if real else ["A", "B"]:
        for k in ("one", "many"):
            o = out[group][k]
            print(
                group,
                k,
                o["success"],
                o["snap_plus_nms_vs_pre"],
                {s: v["auc"] for s, v in o["confidence"].items()},
            )
    return replay


def author(suite, replay):
    real = suite == "eth"
    n = 713 if real else 200
    ref = read_rows(f"author_{suite}", n)
    same_label_keys(ref, replay)
    plus = read_rows(f"plus_{suite}", n)
    assert set(plus) == set(replay)
    out = {}
    for g in (
        ["all", *SCENES]
        if real
        else ["A", "B", *(f"{s}/{m}" for s in "AB" for m in (2, 4, 6, 8, 12))]
    ):
        tags = [k for k in ref if g == "all" or k.startswith(g + "/")]
        out[g] = {}
        for mode in ("one", "many"):
            assert all(
                ref[k][mode]["n_corr"] == replay[k][mode]["n_corr"] for k in tags
            )
            info = bank_stats([(ref[k][mode], ref[k]["gt"]) for k in tags], real)
            vals = defaultdict(list)
            for k in tags:
                p = replay[k][mode]
                gt = replay[k]["gt"]
                baseline = indicators(ref[k][mode], gt, real)
                ours = indicators(p, gt, real)
                for method in ("full", "direct", "direct_snap", "tcd", "oracle"):
                    vals["sc2_" + method].append(baseline[method])
                for method in ("full", "tcd", "oracle"):
                    vals["our_" + method].append(ours[method])
                pick = plus[k]["fixed_pool_picks"][mode]
                vals["fixed_fs"].append(
                    False if pick is None else bool(ok(p["after"][pick], gt, real))
                )
                for c in ("direct", "direct_snap"):
                    vals["plus_" + c].append(bool(ok(plus[k][c], gt, real)))
            out[g][mode] = dict(
                n=len(tags),
                success={k: sum(v) for k, v in vals.items()},
                full_vs={
                    m: paired(vals["our_full"], v)
                    for m, v in vals.items()
                    if m != "our_full"
                },
                author_bank_confidence=info["confidence"],
                fs_no_pick=sum(plus[k]["fixed_pool_picks"][mode] is None for k in tags),
                top1_match_discrepancies=sum(
                    plus[k]["changed_match_rows"] for k in tags
                ),
            )
        if g in ("all", "A", "B"):
            print(suite, g, "author", *(out[g][m]["success"] for m in ("one", "many")))
    write_json(f"author_{suite}_summary.json", out)


def controlled(replay):
    ablate = read_rows("ablate", 200)
    same_label_keys(ablate, replay)
    corrected = read_rows("paired", 220)
    anchor = read_rows("anchor", 300)
    blind = read_rows("blind", 200)
    out = {"same_winner_replay": 0, "same_candidate_arrays": 0}
    for k, r in ablate.items():
        a = replay[k]["one"]
        out["same_winner_replay"] += int(
            np.array_equal(a["after"][a["winner"]], r["after"][r["picks"]["full"]])
        )
        out["same_candidate_arrays"] += int(np.array_equal(a["after"], r["after"]))
    for group in ("A", "B", "independent", "grid", "both"):
        data = []
        for m in (2, 4, 6, 8, 12):
            rows = []
            for j in range(20):
                if group in ("A", "B"):
                    r = ablate[f"{group}/{m}/{j}"]
                elif group == "grid" and m < 6:
                    r = ablate[f"B/{m}/{j}"]
                else:
                    key = "independent" if group == "both" and m < 6 else group
                    r = corrected[f"{key}/{m}/{j}"]
                    assert r["gt"] == ablate[f"B/{m}/{j}"]["gt"]
                rows.append((r, r["gt"]))
            data.extend(rows)
            out[f"{group}/{m}"] = bank_stats(rows, False)
        out[group] = bank_stats(data, False)
        full = [indicators(r, gt)["full"] for r, gt in data]
        if group == "B":
            ref = full
        elif group not in ("A", "B"):
            out[group]["vs_original"] = paired(full, ref)
        print(group, out[group]["success"], out[group].get("vs_original"))
    for db in [anchor, blind]:
        for label in sorted(set(k.rsplit("/", 1)[0] for k in db)):
            data = select_rows(db, label)
            assert len(data) == 50
            end = [(r, r["gt"]) for r in data]
            stress = [(r["injected_only"], r["gt"]) for r in data]
            out[label] = bank_stats(end, False)
            out[label]["injected_only"] = bank_stats(stress, False)
            assert out[label]["injected_only"]["success"]["oracle"] == len(data)
            for name, entries in (("end", end), ("frozen", stress)):
                if label.startswith("A"):
                    shifted = 0
                    for p, g in entries:
                        gt = np.array(g)
                        gt[:3, 3] += gt[:3, 0] * 2
                        shifted += int(indicators(p, gt)["full"])
                    out[label][name + "_shifted"] = shifted
                else:
                    # Report success at any clone and the random-label null probability.
                    exact = 0
                    for (p, _), obs in zip(entries, data, strict=True):
                        pose = p["after"][p["picks"]["full"]]
                        exact += int(
                            any(
                                bool(ok(pose, g0))
                                for g0 in obs["injected_only"]["after"]
                            )
                        )
                    out[label][name + "_any_clone"] = exact
                    if label.startswith("B0"):
                        pred = (
                            out[label] if name == "end" else out[label]["injected_only"]
                        )
                        out[label][name + "_chance_p"] = (
                            float(
                                binomtest(
                                    pred["success"]["full"],
                                    exact,
                                    1 / int(label.split("/")[1]),
                                ).pvalue
                            )
                            if exact
                            else None
                        )
            print(
                label,
                out[label]["success"],
                "frozen",
                out[label]["injected_only"]["success"],
            )
    write_json("controlled_summary.json", out)


def summary_csv():
    items = []
    for name in ["eth", "synthetic"]:
        src = json.loads((OUT / f"author_{name}_summary.json").read_text())
        for label, record in src.items():
            for mode, p in record.items():
                for metric, count in p["success"].items():
                    if mode == "many" and metric in ("plus_direct", "plus_direct_snap"):
                        continue
                    items.append([name, label, mode, metric, count, p["n"]])
    data = json.loads((OUT / "controlled_summary.json").read_text())
    for label, row in data.items():
        if isinstance(row, dict):
            for phase, p in (
                ("estimated", row),
                ("injected_only", row.get("injected_only")),
            ):
                if p is not None:
                    for k, v in p["success"].items():
                        items.append(["controls", label, phase, k, v, p["n"]])
    with (OUT / "counts.csv").open("w") as stream:
        w = csv.writer(stream)
        w.writerow(
            [
                "suite",
                "group",
                "input_or_pool",
                "method",
                "succeeded",
                "n",
                "recall_pct",
            ]
        )
        for row in items:
            w.writerow([*row, round(100 * row[-2] / row[-1], 3)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--part",
        choices=["all", "eth", "synthetic", "controls", "authors"],
        default="all",
    )
    args = p.parse_args()
    for suite in ("eth", "synthetic"):
        if args.part in ("all", suite, "authors") or (
            args.part == "controls" and suite == "synthetic"
        ):
            replay = original(suite)
            if args.part in ("all", "authors"):
                author(suite, replay)
            if suite == "synthetic" and args.part in ("all", "controls"):
                controlled(replay)
    if args.part == "all":
        summary_csv()


if __name__ == "__main__":
    main()
