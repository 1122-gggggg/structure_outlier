"""Fetch the eight real 3DMatch fragment/evaluation ZIPs from the project website."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/3DMatch"
BASE = "https://3dvision.princeton.edu/projects/2016/3DMatch/downloads/scene-fragments/"
SCENES = (
    "7-scenes-redkitchen",
    "sun3d-home_at-home_at_scan1_2013_jan_1",
    "sun3d-home_md-home_md_scan9_2012_sep_30",
    "sun3d-hotel_uc-scan3",
    "sun3d-hotel_umd-maryland_hotel1",
    "sun3d-hotel_umd-maryland_hotel3",
    "sun3d-mit_76_studyroom-76-1studyroom2",
    "sun3d-mit_lab_hj-lab_hj_tea_nov_2_2012_scan1_erika",
)


def download(path):
    url = BASE + path.name
    if not path.exists():
        temp = path.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=60) as req, temp.open("wb") as stream:
            while block := req.read(2**20):
                stream.write(block)
            assert stream.tell() == int(
                req.headers.get("Content-Length", stream.tell())
            )
        with zipfile.ZipFile(temp) as archive:
            assert archive.testzip() is None
        temp.rename(path)
    with path.open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    with zipfile.ZipFile(path) as archive:
        count = len(archive.namelist())
        assert any(
            f.endswith("gt.info" if path.stem.endswith("-evaluation") else ".ply")
            for f in archive.namelist()
        )
    print(path.name, path.stat().st_size, count, checksum, flush=True)
    return dict(bytes=path.stat().st_size, url=url, sha256=checksum)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT / "audit/out/3dmatch_manifest.json"
    manifest = {}
    for scene in SCENES:
        for suffix in ("-evaluation", ""):
            name = scene + suffix + ".zip"
            manifest[name] = download(OUTPUT / name)
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text()) == manifest
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
