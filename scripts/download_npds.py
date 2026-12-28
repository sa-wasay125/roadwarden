"""Download the IURS Indian Number Plate Dataset (NPDS, CC BY 4.0) from Mendeley Data, SHA-256 verified.

    python scripts/download_npds.py        # -> data/raw/npds/ (unzipped, COCO annotations)

Talaviya, V., Kathiriya, H., Patel, V., Patel, K., Kevadiya, P., Trivedi, H. Indian Number Plate
Dataset (IURS) - NPDS. Mendeley Data, V1. doi:10.17632/sxrnr7hwtk.1. Licence: CC BY 4.0.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

API = "https://data.mendeley.com/public-api/datasets/sxrnr7hwtk"
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "npds"
UA = {"User-Agent": "roadwarden-dataset-downloader/1.0"}  # the site refuses Python's default client name


def get(url, timeout=120):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout)


def metadata(tries: int = 6) -> dict:
    """The API intermittently answers 'dataset not found' for a live dataset; retry."""
    import time

    for i in range(tries):
        meta = json.loads(get(API, 60).read(), strict=False)
        if "files" in meta:
            return meta
        time.sleep(3 * (i + 1))
    raise RuntimeError(f"dataset record unavailable: {meta}")


def main():
    meta = metadata()
    assert meta["data_licence"]["short_name"] == "CC BY 4.0", meta["data_licence"]
    (f,) = meta["files"]
    OUT.mkdir(parents=True, exist_ok=True)
    zpath = OUT.parent / "npds.zip"
    want = f["content_details"]["sha256_hash"]
    h = hashlib.sha256()
    if not (zpath.exists() and zpath.stat().st_size == f["size"]):
        with get(f["content_details"]["download_url"], 600) as r, open(zpath, "wb") as fo:
            shutil.copyfileobj(r, fo, 1 << 20)
    with open(zpath, "rb") as fi:
        for chunk in iter(lambda: fi.read(1 << 20), b""):
            h.update(chunk)
    assert h.hexdigest() == want, "hash mismatch"
    with zipfile.ZipFile(zpath) as z:
        for m in z.infolist():  # refuse paths that escape the output folder
            if m.filename.startswith("/") or ".." in Path(m.filename).parts:
                raise ValueError(f"unsafe path in zip: {m.filename}")
        z.extractall(OUT)
    (OUT / "LICENSE.txt").write_text(f"{__doc__}\nLicence text: {meta['data_licence']['url']}\n")
    zpath.unlink()
    print("verified and extracted to", OUT)


if __name__ == "__main__":
    main()
