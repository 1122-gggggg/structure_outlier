import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

SCENES = ["gazebo_summer", "gazebo_winter", "wood_autmn", "wood_summer"]
BASE_API = "https://huggingface.co/api/datasets/Nannn514/spinnet/tree/main/ETH"
BASE_RAW = "https://huggingface.co/datasets/Nannn514/spinnet/resolve/main"


def list_tree(rel_path: str) -> list[dict]:
    url = f"{BASE_API}/{rel_path}"
    items = json.loads(urllib.request.urlopen(url, timeout=30).read().decode())
    files = []
    for it in items:
        if it["type"] == "file":
            files.append({"path": it["path"], "size": int(it.get("size", 0))})
        elif it["type"] == "directory":
            sub = it["path"][len("ETH/"):]
            files.extend(list_tree(sub))
    return files


def download_file(file_info: dict, data_root: str) -> str:
    rel = file_info["path"]  # starts with ETH/...
    expected_size = file_info["size"]
    dst = os.path.join(data_root, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst) and expected_size > 0 and os.path.getsize(dst) == expected_size:
        return f"skip {rel}"
    url = f"{BASE_RAW}/{rel}"
    tmp = dst + ".part"
    with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            out.write(chunk)
    os.replace(tmp, dst)
    if expected_size > 0 and os.path.getsize(dst) != expected_size:
        raise RuntimeError(f"Size mismatch for {rel}: got {os.path.getsize(dst)}, expected {expected_size}")
    return f"ok   {rel}"


def main():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
    all_files = []
    for sc in SCENES:
        sc_files = list_tree(sc)
        print(f"Found {len(sc_files)} files for {sc}")
        all_files.extend(sc_files)

    print(f"Downloading {len(all_files)} total files into {root}/ETH ...")
    done = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(download_file, f, root) for f in all_files]
        for fut in as_completed(futs):
            fut.result()
            done += 1
            if done % 50 == 0 or done == len(all_files):
                print(f"  progress: {done}/{len(all_files)}")
    print("ETH download complete.")


if __name__ == "__main__":
    main()
