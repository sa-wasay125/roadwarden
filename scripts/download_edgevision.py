"""Download the EdgeVision helmet dataset (CC BY 4.0) from Mendeley Data, verifying every file.

    python scripts/download_edgevision.py            # -> data/raw/edgevision/{images,labels}, data.yaml

Gajjar, K., Patel, N., Patel, R., Patel, K., Dabhi, C., Trivedi, H., Goyani, M., Bhatt, C. (2026).
EdgeVision Dataset. Mendeley Data, V1. doi:10.17632/j82bnw7gsr.1. Licence: CC BY 4.0.
Only images and YOLO labels are fetched; each file is checked against its published SHA-256.
"""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API = "https://data.mendeley.com/public-api/datasets/j82bnw7gsr"
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "edgevision"
CLASSES = ["BikeWithRider", "NoHelmet", "Helmet"]  # fixed order, per the dataset description
UA = {"User-Agent": "roadwarden-dataset-downloader/1.0"}  # the site refuses Python's default client name


def get(url: str, timeout: int = 120) -> bytes:
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()


def fetch(f) -> str:
    name = f["filename"]
    sub = "images" if name.lower().endswith((".jpg", ".jpeg", ".png")) else "labels"
    dst = OUT / sub / name
    want = f["content_details"]["sha256_hash"]
    if dst.exists() and hashlib.sha256(dst.read_bytes()).hexdigest() == want:
        return "cached"
    for attempt in range(4):
        try:
            data = get(f["content_details"]["download_url"])
            if hashlib.sha256(data).hexdigest() != want:
                raise ValueError("hash mismatch")
            dst.write_bytes(data)
            return "ok"
        except Exception as e:  # noqa: BLE001 - retry any network error
            err = e
    return f"FAILED {name}: {err}"


def main():
    meta = json.loads(get(API, 60))
    assert meta["data_licence"]["short_name"] == "CC BY 4.0", meta["data_licence"]
    files = [f for f in meta["files"] if f["filename"].lower().endswith((".jpg", ".jpeg", ".png", ".txt"))
             and f["filename"] != "classes.txt"]
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    (OUT / "labels").mkdir(parents=True, exist_ok=True)
    (OUT / "data.yaml").write_text("names: " + json.dumps(CLASSES) + "\n")
    (OUT / "LICENSE.txt").write_text(f"{__doc__}\nLicence text: {meta['data_licence']['url']}\n")
    done, failed = 0, []
    with ThreadPoolExecutor(16) as ex:
        for r in ex.map(fetch, files):
            done += 1
            if r.startswith("FAILED"):
                failed.append(r)
            if done % 500 == 0:
                print(f"{done}/{len(files)}", flush=True)
    print(f"{done - len(failed)}/{len(files)} files verified; failed: {len(failed)}")
    for r in failed[:20]:
        print(r)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
