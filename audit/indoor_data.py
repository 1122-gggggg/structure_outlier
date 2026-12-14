"""Read public 3DMatch fragments and GT. CPU scoring follows the released MATLAB."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import re
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation

from get_3dmatch import SCENES, OUTPUT, ROOT
from check_original import OUT, write_json


def validate_downloads():
    for name, base in (("3dmatch", OUTPUT), ("3dlomatch", OUTPUT / "3DLoMatch")):
        manifest = json.loads((OUT / f"{name}_manifest.json").read_text())
        assert len(manifest) == 16
        for rel, meta in manifest.items():
            file = base / rel
            with file.open("rb") as stream:
                assert (
                    hashlib.file_digest(stream, "sha256").hexdigest() == meta["sha256"]
                )
            assert file.stat().st_size == meta["bytes"]
    for line in (OUT / "indoor_protocol.sha256").read_text().splitlines():
        digest, s = line.split("  ", 1)
        assert hashlib.sha256((ROOT / s).read_bytes()).hexdigest() == digest, s


def parse_blocks(blob, dim):
    lines = blob.decode().strip().splitlines()
    assert len(lines) % (dim + 1) == 0
    out = {}
    for start in range(0, len(lines), dim + 1):
        i, j, n = map(int, lines[start].split())
        assert 0 <= i < j < n and (i, j) not in out
        mat = np.array(
            [line.split() for line in lines[start + 1 : start + 1 + dim]], float
        )
        assert mat.shape == (dim, dim) and np.isfinite(mat).all()
        if dim == 4:
            assert np.allclose(mat[3], [0, 0, 0, 1])
        else:
            assert np.allclose(mat, mat.T) and (mat[0, 0] > 0 or np.all(mat == 0))
        out[i, j] = (n, mat)
    return out


def read_ply(z, scene, i):
    data = z.read(f"{scene}/cloud_bin_{i}.ply")
    header, sep, content = data.partition(b"end_header\n")
    assert sep and b"format binary_little_endian 1.0" in header
    assert re.findall(rb"property (\S+) (\S+)", header) == [
        (b"float", a) for a in (b"x", b"y", b"z")
    ]
    count = int(re.search(rb"element vertex (\d+)", header)[1])
    xyz = np.frombuffer(content, dtype="<f4").reshape(count, 3)
    assert len(xyz) > 0 and np.isfinite(xyz).all()
    return xyz


@lru_cache(maxsize=8)
def labels(scene):
    with ZipFile(OUTPUT / f"{scene}-evaluation.zip") as z:
        gt = parse_blocks(z.read(f"{scene}-evaluation/gt.log"), 4)
        info = parse_blocks(z.read(f"{scene}-evaluation/gt.info"), 6)
    lo = OUTPUT / "3DLoMatch" / scene
    lo_gt = parse_blocks((lo / "gt.log").read_bytes(), 4)
    lo_info = parse_blocks((lo / "gt.info").read_bytes(), 6)
    n = next(iter(gt.values()))[0]
    out = {}
    for name, d, measures in (("match", gt, info), ("low", lo_gt, lo_info)):
        assert list(d) == list(measures)
        for key, (num, g) in d.items():
            assert num == measures[key][0] == n
            entry = out.setdefault(key, dict(gt=g, info={}))
            assert np.allclose(entry["gt"], g, rtol=0, atol=1e-10)
            entry["info"][name] = measures[key][1]
            if measures[key][1][0, 0] == 0:
                assert (scene, name, key) == (SCENES[2], "low", (23, 25))
    return n, dict(sorted(out.items()))


def registration_error(poses, gt, information):
    """v.T Info v / Info[0,0] with quaternion scalar >=0. Robust near pi."""
    p = np.asarray(poses, dtype=float)
    if information[0, 0] == 0:
        return np.full(p.shape[:-2], np.inf)
    err = np.linalg.solve(gt, p)
    r = err[..., :3, :3]
    qw = 0.5 * np.sqrt(np.maximum(0, 1 + np.trace(r, axis1=-1, axis2=-2)))
    q = np.stack(
        [
            r[..., 2, 1] - r[..., 1, 2],
            r[..., 0, 2] - r[..., 2, 0],
            r[..., 1, 0] - r[..., 0, 1],
        ],
        axis=-1,
    ) / (4 * np.maximum(qw, 1e-6)[..., None])
    bad = qw < 1e-6
    if np.any(bad):
        q[bad] = Rotation.from_matrix(r[bad]).as_quat(canonical=True)[:, :3]
    v = np.concatenate([err[..., :3, 3], q], axis=-1)
    return np.einsum("...i,ij,...j->...", v, information, v) / information[0, 0]


def audit_inputs(check_xyz=True):
    validate_downloads()
    result = {}
    for scene in SCENES:
        n, pairs = labels(scene)
        with ZipFile(OUTPUT / f"{scene}.zip") as z:
            assert len([name for name in z.namelist() if name.endswith(".ply")]) == n
            sizes = [len(read_ply(z, scene, i)) for i in range(n)] if check_xyz else []
        with ZipFile(OUTPUT / f"{scene}-evaluation.zip") as z:
            ref = parse_blocks(z.read(f"{scene}-evaluation/3dmatch.log"), 4)
        flags = {}
        for name in ("match", "low", "both"):
            keys = [
                (i, j)
                for (i, j), row in pairs.items()
                if name in row["info"] or (name == "both" and len(row["info"]) == 2)
            ]
            flags[name] = dict(
                all=len(keys), nonadjacent=sum(j > i + 1 for i, j in keys)
            )
        denom = flags["match"]["nonadjacent"]
        correct = pred = 0
        for (i, j), (_, pose) in ref.items():
            if j <= i + 1:
                continue
            pred += 1
            row = pairs.get((i, j))
            if row and "match" in row["info"]:
                e = registration_error(pose, row["gt"], row["info"]["match"])
                correct += int(e <= 0.04)
        flags["reference"] = dict(
            good=correct,
            pred=pred,
            gt=denom,
            recall=correct / denom,
            precision=correct / pred,
        )
        flags.update(scans=n, unique_pairs=len(pairs), points=sizes)
        result[scene] = flags
        print(scene, flags["match"], flags["low"], flags["reference"])
    assert sum(v["unique_pairs"] for v in result.values()) == 3304
    totals = {
        k: {s: sum(v[k][s] for v in result.values()) for s in ("all", "nonadjacent")}
        for k in ("match", "low", "both")
    }
    totals["reference"] = {
        s: float(np.mean([r["reference"][s] for r in result.values()]))
        for s in ("recall", "precision")
    }
    print(totals)
    if check_xyz:
        write_json("indoor_inputs.json", dict(scenes=result, totals=totals))


if __name__ == "__main__":
    audit_inputs()
