"""Does S/(S+C) notice wrong but self-consistent winners? Anchor and colonnade controls."""
from __future__ import annotations
import numpy as np
import torch
from check_original import auc, write_json
from controlled import cases, synthetic_inputs
from replay import OUT  # noqa: F401  (sets import paths)
from src import registration_v2 as v2
from summarize import ok, read_rows


def main():
    out = {}
    for suite, n in (("anchor", 300), ("ablate", 200), ("paired", 220)):
        table = read_rows(suite, n)
        for key, (x, y, _, ox, oy), _, sf, _ in cases(suite, 50):
            r = table[key]
            src, tgt = synthetic_inputs(x, y, ox, oy, sf)
            end = np.asarray(r["after"], np.float32)
            res = v2.verify(torch.as_tensor(end, device="cuda"), src, tgt, 0.14, 0.12)
            w = res["picks"]["static_rarity"]
            s = float(res["scores"]["support"][w])
            c = (s - float(res["scores"]["net"][w])) / 0.8
            out.setdefault(f"{suite}/{key.split('/')[0]}", []).append((bool(ok(end, r["gt"])[w]), s / (s + c)))
    summary = {}
    for k, rows in out.items():
        y = np.array([a for a, _ in rows])
        v = np.array([b for _, b in rows])
        summary[k] = dict(n=len(y), correct=int(y.sum()), auc=auc(y, v),
                          agreement_quartiles=np.quantile(v, (0.25, 0.5, 0.75)).round(4).tolist())
        print(k, summary[k])
    pool = [q for k in ("anchor/A0", "anchor/A109", "anchor/Ashift") for q in out[k]]
    summary["A0+A109+Ashift"] = dict(n=len(pool), auc=auc([a for a, _ in pool], [b for _, b in pool]))
    print("A0+A109+Ashift", summary["A0+A109+Ashift"])
    write_json("confidence_adversarial.json", summary)


if __name__ == "__main__":
    main()
