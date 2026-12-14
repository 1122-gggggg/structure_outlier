"""Give RegScorer its best chance out of domain: shrink scenes toward indoor scale.

RegScorer is trained on 3DMatch with absolute 0.025 m voxels. Points and candidate
translations are multiplied by the same factor, which leaves the ranking problem
unchanged. Every factor is reported. Picking the best one afterwards is an upper bound
in favour of RegScorer, not a fair deployment number.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from check_original import write_json
from reg_control import eth_scans, evaluate, model, synthetic
from replay import OUT
from summarize import ok, read_rows

SCALES = (0.4, 0.2, 0.1)


def scaled(pools, f):
    out = {}
    for k, p in pools.items():
        q = p.copy()
        q[:, :3, 3] *= f
        out[k] = q
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ref", type=Path, required=True)
    ref = p.parse_args().ref.resolve()
    truth = {k: r["gt"] for k, r in read_rows("replay_eth_18271", 713).items()}
    for s, n in (("ablate", 200), ("paired", 220), ("anchor", 300)):
        truth.update({f"{s}/{k}": r["gt"] for k, r in read_rows(s, n).items()})
    tally, log = {}, []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "s.npy"
        m, o3d = model(ref, path)
        for is_eth, gen in ((False, synthetic), (True, eth_scans)):
            for key, x, y, pools, seed in gen():
                if key.startswith("blind/"):
                    continue
                good = {k: ok(v, truth[key], is_eth) for k, v in pools.items()}
                for f in SCALES:
                    s = evaluate(m, o3d, x * f, y * f, scaled(pools, f), seed, path)
                    log.append(dict(key=key, scale=f, scores=s))
                    for k in pools:
                        g = f"eth/{k}" if is_eth else "/".join(key.split("/")[:2])
                        t = tally.setdefault(g, {"n": 0, "oracle": 0, **{str(c): 0 for c in SCALES}})
                        t[str(f)] += int(good[k][int(np.argmax(s[k]))])
                        if f == SCALES[0]:
                            t["n"] += 1
                            t["oracle"] += int(good[k].any())
    (OUT / "regscorer_scaled.jsonl").write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in log))
    write_json("regscorer_scaled_summary.json", tally)
    for k, v in tally.items():
        print(k, v)


if __name__ == "__main__":
    main()
