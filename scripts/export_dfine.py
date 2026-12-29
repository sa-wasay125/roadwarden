"""Export the D-FINE COCO detector (Apache-2.0) to ONNX, so RoadWarden can run without PyTorch or Ultralytics.

    pip install -e ".[train]"
    python scripts/export_dfine.py                      # -> weights/dfine_s.onnx
    python scripts/export_dfine.py --size n --imgsz 640

Input: RGB image stretched to a square, values 0-1, batch of 1 or more. Outputs: class logits and boxes (cx, cy, w, h in 0-1).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"n": ("ustc-community/dfine-nano-coco", "066438d3d8f0da137a37b38fdf3368fd4afceced"),
          "s": ("ustc-community/dfine-small-coco", "f79e65b5fbb33ceb9d3ebba042955d7410c608f8"),
          "m": ("ustc-community/dfine-medium-coco", "4ab9f5e466432f4fcf9a9a023da6aa5ecc9c9829")}


def half(m) -> None:
    """Store large weights as 16-bit and widen them when the model loads: half the file size, same speed."""
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    casts = []
    for t in m.graph.initializer:
        if t.data_type == TensorProto.FLOAT and np.prod(t.dims) > 1000:
            v, name = numpy_helper.to_array(t), t.name
            if np.abs(v).max() < 6e4:
                t.CopyFrom(numpy_helper.from_array(v.astype(np.float16), name + "_16"))
                casts.append(helper.make_node("Cast", [name + "_16"], [name], to=TensorProto.FLOAT))
    nodes = casts + list(m.graph.node)
    del m.graph.node[:]
    m.graph.node.extend(nodes)


def export(model, names: dict[int, str], out: Path, imgsz: int, source: str, licence: str,
           score_ref: float | None = None) -> None:
    """Shared with train_plates_dfine.py. Names, size, source and licence travel inside the file."""
    import onnx
    import torch

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.m = model.eval()

        def forward(self, images):
            o = self.m(pixel_values=images)
            return o.logits, o.pred_boxes

    x = torch.rand(1, 3, imgsz, imgsz)
    out.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(Net(), (x,), str(out), input_names=["images"], output_names=["logits", "boxes"],
                          opset_version=17, dynamo=False, do_constant_folding=True)
    m = onnx.load(str(out))
    props = {"names": json.dumps(names), "imgsz": str(imgsz), "source": source, "license": licence}
    if score_ref:
        props["score_ref"] = str(score_ref)
    onnx.helper.set_model_props(m, props)
    half(m)
    onnx.checker.check_model(m)
    onnx.save(m, str(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", choices=MODELS, default="s")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    from transformers import DFineForObjectDetection

    repo, rev = MODELS[a.size]
    model = DFineForObjectDetection.from_pretrained(repo, revision=rev)
    out = a.out or ROOT / "weights" / f"dfine_{a.size}.onnx"
    names = {i: {"motorbike": "motorcycle"}.get(n, n) for i, n in model.config.id2label.items()}  # COCO's own name
    export(model, names, out, a.imgsz, f"{repo}@{rev}", "Apache-2.0", 0.60)
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
