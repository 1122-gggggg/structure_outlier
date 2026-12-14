"""Prepare a pinned RegScorer checkout and CPU extension in a separate scratch tree."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tarfile
import urllib.request

LOCK = json.loads(Path(__file__).with_name("regscorer_reference.json").read_text())


def verify(path: Path):
    for rel, digest in LOCK["sha256"].items():
        p = path / "regscorer" / rel
        if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError(f"RegScorer source mismatch: {rel}")
    if (
        hashlib.sha256((path / "epoch-2.pth.tar").read_bytes()).hexdigest()
        != LOCK["weight_sha256"]
    ):
        raise ValueError("RegScorer weight mismatch")


def prepare(path):
    path = path.resolve()
    path.mkdir(parents=True, exist_ok=True)
    base = path / "regscorer"
    if not (base / "Score.py").exists():
        url = f"https://codeload.github.com/{LOCK['repo']}/tar.gz/{LOCK['revision']}"
        with urllib.request.urlopen(url, timeout=60) as r:
            payload = r.read()
        with tarfile.open(fileobj=io.BytesIO(payload)) as tar:
            for member in tar.getmembers():
                if not member.isfile():
                    continue
                rel = member.name.split("/", 1)[1]
                if rel not in LOCK["sha256"]:
                    continue
                data = tar.extractfile(member).read()
                if hashlib.sha256(data).hexdigest() != LOCK["sha256"][rel]:
                    raise ValueError(rel)
                p = base / rel
                if not p.resolve().is_relative_to(base):
                    raise ValueError(rel)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
    w = path / "epoch-2.pth.tar"
    if not w.exists():
        with urllib.request.urlopen(LOCK["weight_url"], timeout=120) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != LOCK["weight_sha256"]:
            raise ValueError("RegScorer release digest mismatch")
        w.write_bytes(data)
    verify(path)
    # All six files are C++ CPU sources. Build against the current torch ABI.
    from torch.utils.cpp_extension import load

    extdir = base / "regscorer"
    files = sorted(str(base / f) for f in LOCK["sha256"] if f.endswith(".cpp"))
    if len(files) != 6:
        raise ValueError("Unexpected CPU extension sources")
    build = base / ".build"
    build.mkdir(exist_ok=True)
    os.environ.setdefault("MAX_JOBS", "2")
    lib = load(
        name="ext",
        sources=files,
        extra_cflags=["-O1", "-g0"],
        build_directory=str(build),
        with_cuda=False,
    )
    shutil.copy(lib.__file__, extdir / "ext.so")
    print("Prepared RegScorer", LOCK["revision"], "in", path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    prepare(p.parse_args().destination)
