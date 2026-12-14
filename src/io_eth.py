import os
import numpy as np


def read_ply_xyz(path: str) -> np.ndarray:
    """Read binary_little_endian or ascii PLY vertex xyz into [N, 3] float32."""
    with open(path, "rb") as f:
        header_lines = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"Unexpected EOF reading PLY header: {path}")
            line_str = line.decode("ascii", errors="ignore").strip()
            header_lines.append(line_str)
            if line_str == "end_header":
                break

        fmt = None
        num_verts = None
        in_vertex = False
        prop_types = []
        for l in header_lines:
            parts = l.split()
            if not parts:
                continue
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] == "element":
                in_vertex = (parts[1] == "vertex")
                if in_vertex:
                    num_verts = int(parts[2])
            elif parts[0] == "property" and in_vertex:
                if parts[1] == "list":
                    raise ValueError(f"List property in vertex not supported: {path}")
                prop_types.append(parts[1])

        if num_verts is None or fmt is None:
            raise ValueError(f"Invalid PLY header in {path}")

        if fmt == "binary_little_endian":
            ply_to_np = {
                "float": "<f4", "float32": "<f4",
                "double": "<f8", "float64": "<f8",
                "uchar": "u1", "uint8": "u1",
                "char": "i1", "int8": "i1",
                "short": "<i2", "int16": "<i2",
                "ushort": "<u2", "uint16": "<u2",
                "int": "<i4", "int32": "<i4",
                "uint": "<u4", "uint32": "<u4",
            }
            if all(p in ("float", "float32") for p in prop_types):
                n_props = len(prop_types)
                arr = np.fromfile(f, dtype="<f4", count=num_verts * n_props)
                if arr.size != num_verts * n_props:
                    raise ValueError(f"Truncated binary PLY {path}: expected {num_verts*n_props}, got {arr.size}")
                return np.ascontiguousarray(arr.reshape(num_verts, n_props)[:, :3], dtype=np.float32)
            else:
                dt = np.dtype([(f"p{k}", ply_to_np[p]) for k, p in enumerate(prop_types)])
                rec = np.fromfile(f, dtype=dt, count=num_verts)
                xyz = np.stack([rec["p0"], rec["p1"], rec["p2"]], axis=-1).astype(np.float32)
                return np.ascontiguousarray(xyz)
        elif fmt == "ascii":
            pts = np.loadtxt(f, dtype=np.float32, max_rows=num_verts)
            return np.ascontiguousarray(pts[:, :3], dtype=np.float32)
        else:
            raise ValueError(f"Unsupported PLY format {fmt} in {path}")


def read_gt_log(path: str) -> list[dict]:
    """
    Read gt.log blocks:
      header: i j num_scans
      4 rows of 4x4 matrix T_gt mapping Hokuyo_j (source) -> Hokuyo_i (target).
    """
    pairs = []
    with open(path, "r") as f:
        lines = [l.strip() for l in f if l.strip()]
    idx = 0
    while idx < len(lines):
        hdr = lines[idx].split()
        if len(hdr) != 3:
            raise ValueError(f"Malformed gt.log header at line {idx}: {lines[idx]}")
        i, j = int(hdr[0]), int(hdr[1])
        mat = np.array([[float(v) for v in lines[idx + 1 + r].split()] for r in range(4)], dtype=np.float64)
        idx += 5
        if i == j:
            continue
        pairs.append({
            "i": i,
            "j": j,
            "src_id": j,
            "tgt_id": i,
            "T_gt": mat,
        })
    return pairs


def read_keypoints(path: str) -> np.ndarray:
    """Read 0-based vertex indices from Hokuyo_*_Keypoints.txt."""
    return np.loadtxt(path, dtype=np.int64).reshape(-1)


def read_overlap_matrix(path: str) -> np.ndarray:
    """Read overlapMatrix.csv into 2D float array."""
    return np.loadtxt(path, delimiter=",", dtype=np.float64)
