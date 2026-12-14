"""Compare RegScorer 2.0 with the rule-based selectors on identical final pools."""

from __future__ import annotations

import json
import sys

import numpy as np

from check_original import paired, write_json
from indoor import SCENES, chunks, read_chunk
from indoor_data import labels, registration_error
from indoor_tables import NAME
from replay import OUT
from summarize import ok, read_rows, score_summary

RULES = ("tcd", "support", "net", "static_rarity", "full")


def rows_indoor(reg):
    for si, sc in enumerate(SCENES):
        pairs = labels(sc)[1]
        for fr in ("projective", "signed"):
            for path, keys in chunks(fr, si):
                for rec, (i, j) in zip(read_chunk(path, keys)[0], keys, strict=True):
                    if j - i <= 1:
                        continue
                    end = np.asarray(rec["snapped"])[rec["keep"]]
                    s = np.asarray(reg[f"{sc}/{j}/{i}"]["scores"][fr])
                    for split, info in pairs[i, j]["info"].items():
                        good = registration_error(end, pairs[i, j]["gt"], info) <= 0.04
                        yield f"{fr}/{split}", NAME[si], good, rec["picks"], s


def rows_eth(reg):
    truth = read_rows("replay_eth_18271", 713)
    for path in sorted(OUT.glob("trace_*.jsonl")):
        for r in map(json.loads, path.read_text().splitlines()):
            for v in ("one", "many"):
                end = np.asarray(r[v]["snapped"])[r[v]["keep"]]
                good = ok(end, truth[r["key"]]["gt"], True)
                yield f"eth/{v}", r["key"].split("/")[0], good, r[v]["picks"], np.asarray(reg[r["key"]]["scores"][v])


def rows_synthetic(reg):
    for src, n in (("ablate", 200), ("paired", 220), ("anchor", 300)):
        for k, r in read_rows(src, n).items():
            good = ok(r["after"], r["gt"])
            fam = k.split("/")[0]
            yield f"{src}/{fam}", fam, good, r["picks"], np.asarray(reg[f"{src}/{k}"]["scores"]["natural"])


def main():
    out = {}
    for name, n, fn in (("synthetic", 920, rows_synthetic), ("eth", 713, rows_eth), ("indoor", 3304, rows_indoor)):
        if len(sys.argv) > 1 and name not in sys.argv[1:]:
            continue
        groups = {}
        for g, scene, good, picks, s in fn(read_rows(f"regscorer_{name}", n)):
            assert len(good) == len(s)
            f = {k: bool(good[picks[k]]) for k in RULES}
            f.update(regscorer=bool(good[s.argmax()]), oracle=bool(good.any()))
            groups.setdefault(g, []).append((scene, f, float(s.max())))
        for g, rs in groups.items():
            m = {k: np.array([f[k] for _, f, _ in rs]) for k in rs[0][1]}
            sc = np.array([x[0] for x in rs])
            macro = {k: float(np.mean([v[sc == u].mean() for u in np.unique(sc)])) for k, v in m.items()}
            out[g] = dict(
                n=len(rs), micro={k: int(v.sum()) for k, v in m.items()}, macro=macro,
                static_vs_reg=paired(m["static_rarity"], m["regscorer"]),
                scene_diff_pp={str(u): round(100 * float(m["static_rarity"][sc == u].mean() - m["regscorer"][sc == u].mean()), 2) for u in np.unique(sc)},
                reg_confidence=score_summary([(f["regscorer"], c) for _, f, c in rs]),
            )
            p = out[g]["static_vs_reg"]
            print(g, len(rs), out[g]["micro"], {k: round(100 * v, 2) for k, v in macro.items()},
                  "static W/L", p["win"], p["loss"], "reg AUROC", out[g]["reg_confidence"]["auc"])
    write_json("regscorer_summary.json", out)


if __name__ == "__main__":
    main()
