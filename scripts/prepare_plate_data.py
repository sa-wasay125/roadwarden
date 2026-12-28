"""Re-split a Roboflow COCO plate dataset by original photo and write a YOLO dataset.

    python scripts/prepare_plate_data.py --src data/raw/npds --out data/plates [--copies 1]
"""
import argparse
import json
from pathlib import Path

from roadwarden.plate_data import prepare

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="data/raw/npds")
ap.add_argument("--out", default="data/plates")
ap.add_argument("--copies", type=int, default=1, help="upright copies kept per original photo")
a = ap.parse_args()
print(json.dumps(prepare(Path(a.src), Path(a.out), copies=a.copies), indent=1))
