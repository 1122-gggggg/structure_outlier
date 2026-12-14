"""Post-hoc, label-free confidence candidates for the static_rarity winner.

Exploratory, not in INDOOR_PROTOCOL v1. Uses stored scores only. A pool with one
candidate keeps a value for every absolute score. Margins are undefined there.
"""
from __future__ import annotations
import json
import numpy as np
from check_original import paired, write_json
from indoor import SCENES, chunks, read_chunk
from indoor_data import labels, registration_error
from indoor_tables import NAME
from replay import OUT
from summarize import ok, read_rows, score_summary

RULES = ("tcd", "support", "net", "fs", "full", "first")


def features(scores, w, n_eval):
    sup = np.asarray(scores["support"])[w]
    con = (sup - np.asarray(scores["net"])[w]) / 0.8
    return dict(support=sup, coverage=sup / n_eval, agreement=sup / (sup + con + 1e-9),
                coverage_x_agreement=sup / n_eval * sup / (sup + con + 1e-9))


def report(rows):
    return {k: {a: s[a] for a in ("auc", "aurc", "n", "success", "top_0.5", "top_0.8")}
            for k in rows[0][1] for s in [score_summary([(g, float(f[k])) for g, f in rows])]}


def main():
    out = {}
    for fr in ("projective", "signed"):
        acc, succ = {}, {}
        for si, sc in enumerate(SCENES):
            pairs = labels(sc)[1]
            for path, keys in chunks(fr, si):
                for r, (i, j) in zip(read_chunk(path, keys)[0], keys, strict=True):
                    if j - i <= 1:
                        continue
                    end = np.asarray(r["snapped"])[r["keep"]]
                    w = r["picks"]["static_rarity"]
                    for sp, info in pairs[i, j]["info"].items():
                        good = registration_error(end, pairs[i, j]["gt"], info) <= 0.04
                        f = {k: good[r["picks"][k]] if r["picks"].get(k, 0) is not None else False
                             for k in RULES if k != "first"}
                        f["first"] = good[0]
                        succ.setdefault(sp, []).append((si, bool(good[w]), {k: bool(v) for k, v in f.items()}))
                        if info[0, 0] > 0:
                            acc.setdefault(sp, []).append((bool(good[w]), features(r["scores"], w, r["n_eval"])))
        for sp, rows in acc.items():
            s = succ[sp]
            scene = np.array([x[0] for x in s])
            a = np.array([x[1] for x in s])
            vs = {}
            for k in RULES:
                b = np.array([x[2][k] for x in s])
                d = [100 * (a[scene == u].mean() - b[scene == u].mean()) for u in range(len(SCENES))]
                vs[k] = dict(macro_pp=float(np.mean(d)), scenes=dict(zip(NAME, np.round(d, 2).tolist())),
                             **{q: paired(a, b)[q] for q in ("win", "loss")})
            out[f"{fr}/{sp}"] = dict(confidence=report(rows), static_vs=vs)
    truth = read_rows("replay_eth_18271", 713)
    for v in ("one", "many"):
        rows = []
        for path in sorted(OUT.glob("trace_*.jsonl")):
            for r in map(json.loads, path.read_text().splitlines()):
                p = r[v]
                w = p["picks"]["static_rarity"]
                pose = np.asarray(p["snapped"])[p["keep"]][w][None]
                # Scan sizes are not stored in the trace. Coverage uses n_eval = 1.
                rows.append((bool(ok(pose, truth[r["key"]]["gt"], True)[0]), features(p["scores"], w, 1)))
        out[f"eth/{v}"] = dict(confidence=report(rows))
    write_json("confidence_posthoc.json", out)
    for g, o in out.items():
        print(g, {k: round(s["auc"], 3) for k, s in o["confidence"].items()},
              {k: round(s["top_0.5"]["risk"], 3) for k, s in o["confidence"].items()})
        for k, s in o.get("static_vs", {}).items():
            print("   static -", k, round(s["macro_pp"], 2), s["win"], s["loss"], list(s["scenes"].values()))


if __name__ == "__main__":
    main()
