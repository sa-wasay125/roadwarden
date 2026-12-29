"""Second opinion from a small vision-language model (VLM) that runs on this computer.

Small detectors miss children and people squeezed together on a bike, so the rider count is often too low.
A VLM looks at the whole picture instead. It is far too slow for every frame (seconds per question), so it is
asked after the run, about a few good pictures of each candidate.

It never decides anything. It can
  * suggest a case the rules missed (marked `source: second_opinion`), and
  * agree or disagree with a case the rules found.
Nothing is removed, and a person still reviews every case.

Model: Qwen3-VL-2B-Instruct, Apache-2.0, at a fixed revision. It is downloaded once (about 4 GB); no picture
ever leaves the computer. The answer is read from the model's probabilities for "yes" and "no", so there is no
free text to parse or to be fooled by.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import median

from .association import assign_riders
from .rules.base import Violation

MODEL, REVISION = "Qwen/Qwen3-VL-2B-Instruct", "89644892e4d85e24eaac8bacfd4f463576704203"


@dataclass(frozen=True)
class Question:
    text: str
    sign: int  # +1: "yes" means violation, -1: "no" means violation
    a: float  # P(violation) = sigmoid(a * log-odds + b), fitted on development photos
    b: float
    yes: float  # P at or above this = violation
    no: float  # P at or below this = no violation; in between = unsure

    def p(self, log_odds: float) -> float:
        return 1 / (1 + math.exp(-(self.a * self.sign * log_odds + self.b)))

    def verdict(self, p: float) -> str:
        return "violation" if p >= self.yes else "no violation" if p <= self.no else "unsure"


# Fitted by `python scripts/vlm_benchmark.py --split dev`; see docs/results/second_opinion.md
QUESTIONS = {
    "triple_riding": Question("Are there three or more people riding on this motorcycle? Answer yes or no.",
                              1, 1.073, -2.887, 0.5, 0.2),
    "no_helmet": Question("Is the person in the centre wearing a motorcycle helmet? Answer yes or no.",
                          -1, 0.379, 1.123, 0.7, 0.2),
}


class LocalVLM:
    """`log_odds(image, question)` = log P(yes) - log P(no). Loaded on first use."""

    def __init__(self, model: str = MODEL, revision: str | None = REVISION, max_side: int = 448):
        self.name, self.revision, self.max_side = model, revision, max_side
        self.model = None

    def _load(self):
        import os

        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        try:
            import torch
            from huggingface_hub import snapshot_download
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as e:
            raise SystemExit(f'the second opinion needs: pip install "roadwarden[vlm]" ({e})') from None
        torch.set_num_threads(os.cpu_count() or 1)  # Ultralytics limits PyTorch to one thread when imported
        kw = {"revision": self.revision, "allow_patterns": ["*.json", "*.txt", "*.jinja", "*.safetensors"]}
        try:
            path = snapshot_download(self.name, local_files_only=True, **kw)
        except Exception:  # not here yet
            print(f"downloading {self.name} (about 4 GB, once)")
            path = snapshot_download(self.name, **kw)
        self.proc = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.float32, local_files_only=True).eval()
        first = lambda ws: sorted({self.proc.tokenizer.encode(w, add_special_tokens=False)[0] for w in ws})  # noqa: E731
        self.yes, self.no = first(["Yes", " Yes", "yes", " yes"]), first(["No", " No", "no", " no"])

    def log_odds(self, image, question: str) -> float:
        import cv2
        import torch
        from PIL import Image

        if self.model is None:
            self._load()
        s = min(4.0, self.max_side / max(image.shape[:2]))
        image = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        msg = [{"role": "user", "content": [{"type": "image", "image": Image.fromarray(image[:, :, ::-1])},
                                            {"type": "text", "text": question}]}]
        x = self.proc.apply_chat_template(msg, add_generation_prompt=True, tokenize=True, return_dict=True,
                                          return_tensors="pt")
        with torch.inference_mode():
            z = self.model(**x, logits_to_keep=1).logits[0, -1].float()
        return float(torch.logsumexp(z[self.yes], 0) - torch.logsumexp(z[self.no], 0))


def cut(frame, box):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    return frame[max(0, y1):max(1, min(h, y2)), max(0, x1):max(1, min(w, x2))]


def bike_region(bike_box, rider_boxes=()):
    """The bike with everyone on it. A detected bike box often stops at the seat, so look above it too."""
    boxes = [bike_box, *rider_boxes]
    x1, y1 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x2, y2 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    w, bh = x2 - x1, bike_box[3] - bike_box[1]
    if not rider_boxes:
        y1 -= 0.6 * bh
    return (x1 - 0.08 * w, y1 - 0.06 * (y2 - y1), x2 + 0.08 * w, y2 + 0.04 * (y2 - y1))


def head_region(head):
    """A head with shoulders and some surroundings: context the 128 px classifier never sees."""
    x1, y1, x2, y2 = head
    cx, cy, s = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1)
    return (cx - 1.1 * s, cy - 0.8 * s, cx + 1.1 * s, cy + 1.4 * s)


class SecondOpinion:
    """Collects pictures during a run (`update`), asks the model afterwards (`finish`).

    Memory: `shots` small pictures per vehicle, nothing else."""

    def __init__(self, vlm=None, shots: int = 3, min_h: float = 80.0, min_head: float = 20.0, gap_s: float = 0.4,
                 max_questions: int = 200, types: tuple[str, ...] = ("triple_riding",)):
        # "no_helmet" also works, but is off: the measured gain was too small to tell from chance
        self.types = types
        self.vlm = vlm or LocalVLM()
        self.shots, self.min_h, self.min_head, self.gap_s = shots, min_h, min_head, gap_s
        self.max_questions = max_questions  # a busy hour must not turn into a day of questions
        self.reset()

    def reset(self) -> None:
        self.seen: dict[tuple[str, int], dict] = {}
        self.asked = 0

    def _keep(self, key, score, t, idx, box, frame, region, cls, tid, bike=None):
        s = self.seen.setdefault(key, {"shots": []})
        sh = s["shots"]
        slot = int(t / self.gap_s)  # best picture per time slot, so the pictures differ
        near = next((q for q in sh if q["slot"] == slot), None)
        if near is None and len(sh) >= self.shots:
            near = min(sh, key=lambda q: q["score"])
        if near is not None:
            if score <= near["score"]:
                return
            sh.remove(near)
        sh.append({"score": score, "slot": slot, "t": t, "idx": idx, "box": tuple(box), "cls": cls, "id": tid, "bike": bike,
                   "img": cut(frame, region).copy()})

    def update(self, ctx) -> None:
        """Remember the best views of every motorcycle that carries somebody, and of each rider's head."""
        from .helmet import head_box

        if ctx.frame is None:
            return
        H, W = ctx.frame.shape[:2]
        tracks = {tr.id: tr for tr in ctx.tracks}
        owned = assign_riders(ctx.dets)
        for d in ctx.dets:
            tr = tracks.get(d.track_id)
            if d.cls != "motorcycle" or tr is None or tr.stable_cls != "motorcycle":
                continue
            riders = owned.get(d.track_id, [])
            region = bike_region(d.box, [r.box for r in riders])
            if region[3] - region[1] < self.min_h or d.box[0] < 2 or d.box[2] > W - 2 or d.box[3] > H - 2 or not riders:
                continue  # too small, cut off by the frame, or parked with nobody on it
            if "triple_riding" in self.types:
                self._keep(("triple_riding", tr.root), (region[3] - region[1]) * d.conf, ctx.t, ctx.idx, d.box,
                           ctx.frame, region, "motorcycle", d.track_id)
            for r in riders if "no_helmet" in self.types else ():
                rt, hb = tracks.get(r.track_id), head_box(r.box)
                if rt is not None and hb[2] - hb[0] >= self.min_head and hb[1] > -0.2 * (hb[3] - hb[1]):
                    self._keep(("no_helmet", rt.root), (hb[2] - hb[0]) * r.conf, ctx.t, ctx.idx, r.box, ctx.frame,
                               head_region(hb), "person", r.track_id, d.track_id)

    def ask(self, typ: str, root: int) -> dict | None:
        """Median answer over the kept pictures; None if there is no good picture (or no budget left)."""
        shots = self.seen.get((typ, root), {}).get("shots", [])
        if not shots or self.asked + len(shots) > self.max_questions:
            return None
        q = QUESTIONS[typ]
        self.asked += len(shots)
        p = median(q.p(self.vlm.log_odds(s["img"], q.text)) for s in shots)
        return {"verdict": q.verdict(p), "p_violation": round(p, 3), "pictures": len(shots)}

    def finish(self, violations: list[Violation], roots: dict[int, int], borderline: dict[str, set[int]]) -> list[Violation]:
        """Annotate `violations` in place and return suggested extra ones.

        `borderline[type]`: tracks the rules were unsure about. Every bike with riders is checked for triple
        riding, because a missed rider leaves no trace in the rule's own evidence."""
        done = set()
        for v in violations:
            if v.type in self.types:
                key = (v.type, roots.get(v.track_id, v.track_id))
                done.add(key)
                v.details["second_opinion"] = self.ask(*key) or {"verdict": "not asked", "p_violation": None, "pictures": 0}
        unsure = {("no_helmet", roots.get(i, i)) for i in borderline.get("no_helmet", ())}
        new = []
        for key in sorted(self.seen, key=lambda k: -max(s["score"] for s in self.seen[k]["shots"])):
            typ, root = key
            if key in done or (typ == "no_helmet" and key not in unsure):
                continue
            o = self.ask(typ, root)
            if o and o["verdict"] == "violation":
                s = max(self.seen[key]["shots"], key=lambda s: s["score"])
                extra = {"bike_track_id": s["bike"]} if s["bike"] is not None else {}
                new.append(Violation(typ, s["id"], s["t"], s["idx"], o["p_violation"], s["cls"], s["box"],
                                     {"source": "second_opinion", "second_opinion": o, **extra}))
        return new
