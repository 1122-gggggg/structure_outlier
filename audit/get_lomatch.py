"""Fetch only the public Predator low-overlap pair lists and information matrices."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import urllib.request

from get_3dmatch import OUTPUT, ROOT, SCENES

REV = "8c78f125fc58d62ad7d149adf1fed43ed54937e4"
BASE = f"https://raw.githubusercontent.com/prs-eth/OverlapPredator/{REV}/configs/benchmarks/3DLoMatch/"


def fetch(rel):
    path = OUTPUT / "3DLoMatch" / rel
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        payload = path.read_bytes()
    else:
        with urllib.request.urlopen(BASE + rel, timeout=60) as r:
            payload = r.read()
        assert len(payload.splitlines()) % (7 if rel.endswith("info") else 5) == 0
        path.write_bytes(payload)
    return rel, dict(
        url=BASE + rel, sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload)
    )


def main():
    with ThreadPoolExecutor(max_workers=3) as pool:
        manifest = dict(
            pool.map(
                fetch, [s + "/" + k for s in SCENES for k in ("gt.log", "gt.info")]
            )
        )
    target = ROOT / "audit/out/3dlomatch_manifest.json"
    if target.exists():
        assert json.loads(target.read_text()) == manifest
    else:
        target.write_text(json.dumps(manifest, indent=2) + "\n")
    print("Verified", len(manifest), "metadata files")


if __name__ == "__main__":
    main()
