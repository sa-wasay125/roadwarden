"""Number plates: detect, read, repair against the Indian format, and vote per vehicle, or abstain.

A wrong plate on a challan is worse than no plate: it fines an innocent owner. So a reading is only
returned when many frames of the same vehicle agree on a string that is a valid Indian registration.
Anything less is reported as unread, for a human to check.

    LL  DD  LLL  DDDD      state, district (1-2 digits), series (0-3 letters), number
    DD  BH  DDDD L(L)      Bharat series
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from .onnx_models import OnnxModel

STATE_CODES = frozenset(
    "AN AP AR AS BR CH CG DD DL DN GA GJ HR HP JK JH KA KL LA LD MP MH MN ML MZ NL OD OR PY PB RJ "
    "SK TN TS TG TR UP UK UA WB".split()
)
# OCR mix-ups between look-alike glyphs, used only where the format demands the other kind
TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "U": "0", "I": "1", "L": "1", "T": "1", "J": "1", "Z": "2",
            "S": "5", "B": "8", "G": "6", "A": "4", "Y": "7"}
TO_LETTER = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G", "4": "A", "7": "T"}
PLATE_RE = re.compile(r"^([A-Z]{2}\d{1,2}[A-Z]{0,3}\d{4}|\d{2}BH\d{4}[A-Z]{1,2})$")


def _templates() -> list[str]:
    t = ["LL" + "D" * d + "L" * k + "DDDD" for d in (1, 2) for k in (0, 1, 2, 3)]
    return t + ["DDBHDDDDL", "DDBHDDDDLL"]


TEMPLATES = _templates()
# How common each layout is, relative to LL DD LL DDDD: a rarer layout has to be clearly better
# supported by the frames before it wins over a common one with one look-alike swap.
LAYOUT_PRIOR = {t: 1.0 if t == "LLDDLLDDDD" else 0.9 if t in ("LLDDLDDDD", "LLDDLLLDDDD") else 0.75
                for t in TEMPLATES}
SERIES_BANNED = set("IO")  # series letters skip I and O (too close to 1 and 0)


def clean(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def fit(text: str, tpl: str) -> tuple[str, int, int] | None:
    """Fit cleaned text to one layout by swapping look-alike glyphs: (plate, swaps, how many were guesses), or None.

    Past the state code the letters O and I do not exist, so there they can only be 0 and 1: swapping them is no guess."""
    if len(text) != len(tpl):
        return None
    out, edits, guesses = [], 0, 0
    for i, (ch, want) in enumerate(zip(text, tpl)):
        if want in "BH":  # the literal "BH" of the Bharat series
            fixed = want if ch == want or (want, ch) in {("B", "8"), ("H", "4")} else None
        elif want == "L":
            fixed = ch if ch.isalpha() else TO_LETTER.get(ch)
            if i >= 2 and fixed in SERIES_BANNED:  # past the state code: a series letter
                fixed = None
        else:
            fixed = ch if ch.isdigit() else TO_DIGIT.get(ch)
        if fixed is None:
            return None
        edits += fixed != ch
        guesses += fixed != ch and not (i >= 2 and want == "D" and ch in SERIES_BANNED)
        out.append(fixed)
    plate = "".join(out)
    if not tpl.startswith("DD"):
        district = plate[2:2 + tpl.count("D", 2, 4)]
        if plate[:2] not in STATE_CODES or int(district) == 0:  # no district is numbered 0
            return None
    return plate, edits, guesses


def repair(text: str, max_edits: int = 2) -> tuple[str | None, int]:
    """Fit raw OCR text to the closest valid plate by swapping look-alike glyphs.

    Returns (plate, edits), or (None, -1) when no layout fits within `max_edits` swaps or the
    state code is unknown. Characters are never invented or dropped: a wrong length is unreadable."""
    s = clean(text)
    best = None
    for tpl in TEMPLATES:
        f = fit(s, tpl)
        if f is None or f[1] > max_edits:
            continue
        key = (-(0.85 ** f[1]) * LAYOUT_PRIOR[tpl], f[1])  # likelihood of the swaps times layout prior
        if best is None or key < best[0]:
            best = (key, f)
    return best[1][:2] if best else (None, -1)


@dataclass
class PlateRead:
    text: str  # raw OCR text, lines joined top to bottom
    conf: float


def join_lines(results) -> PlateRead | None:
    """EasyOCR detail=1 output -> one string. Two-row plates (most motorcycles) are read top row first."""
    items = [(np.asarray(box, float), t, c) for box, t, c in results if clean(t)]
    if not items:
        return None
    hs = [np.ptp(b[:, 1]) for b, _, _ in items]
    rows: list[list] = []
    for b, t, c in sorted(items, key=lambda it: it[0][:, 1].mean()):
        cy = b[:, 1].mean()
        if rows and abs(cy - rows[-1][0][0][:, 1].mean()) < 0.5 * np.median(hs):
            rows[-1].append((b, t, c))
        else:
            rows.append([(b, t, c)])
    parts, confs, lens = [], [], []
    for row in rows:
        for b, t, c in sorted(row, key=lambda it: it[0][:, 0].min()):
            parts.append(clean(t))
            confs.append(float(c))
            lens.append(len(clean(t)))
    conf = float(np.average(confs, weights=lens))
    return PlateRead("".join(parts), conf)


@dataclass
class PlateVerdict:
    plate: str | None  # None = abstained
    status: str  # "read" | "unread"
    n_reads: int
    n_valid: int
    agreement: float
    reason: str = ""


@dataclass
class PlateVoter:
    """Accumulate per-frame reads of one vehicle; decide once, abstaining unless the frames agree.

    Layout first, then letters: the layout (e.g. LL DD LL DDDD) that the most confident frames can be
    fitted to is chosen jointly, every frame is fitted to *that* layout, and each position is voted
    by confidence. A plate is returned only if enough frames fit, and every position wins clearly."""

    # tuned on a dev seed of the synthetic benchmark (scripts/plate_ocr_benchmark.py --tune), scoring a
    # wrong plate as five times worse than an unread one
    min_valid: int = 2
    min_agreement: float = 0.75  # weight share of the winning glyph at the weakest position
    min_layout_share: float = 0.7  # share of read weight that fits the chosen layout
    max_edits: int = 2
    edit_decay: float = 0.85
    reads: list[tuple[str, float]] = field(default_factory=list)

    def add(self, read: PlateRead | None) -> None:
        self.reads.append((clean(read.text), read.conf) if read else ("", 0.0))

    def verdict(self) -> PlateVerdict:
        n = len(self.reads)
        seen = [(t, w) for t, w in self.reads if t]
        total = sum(w for _, w in seen) or 1e-9
        best = None
        for tpl in TEMPLATES:
            fits = []
            for t, w in seen:
                f = fit(t, tpl)
                if f and f[1] <= self.max_edits:
                    fits.append((f[0], w * self.edit_decay ** f[2] * LAYOUT_PRIOR[tpl]))
            if fits:
                score = sum(w for _, w in fits)
                if best is None or score > best[0]:
                    best = (score, tpl, fits)
        if best is None:
            return PlateVerdict(None, "unread", n, 0, 0.0, "no read fits a plate layout")
        score, tpl, fits = best
        nv = len(fits)
        if nv < self.min_valid:
            return PlateVerdict(None, "unread", n, nv, 0.0, f"only {nv} valid reads (< {self.min_valid})")
        out, shares = [], []
        for i in range(len(tpl)):
            votes: Counter = Counter()
            for p, w in fits:
                votes[p[i]] += w
            ch, wt = votes.most_common(1)[0]
            out.append(ch)
            shares.append(wt / sum(votes.values()))
        plate = "".join(out)
        agreement = min(shares)
        layout_share = score / LAYOUT_PRIOR[tpl] / total
        if fit(plate, tpl) is None:
            return PlateVerdict(None, "unread", n, nv, agreement, "vote is not a valid plate")
        if layout_share < self.min_layout_share:
            return PlateVerdict(None, "unread", n, nv, agreement, f"frames disagree on layout ({layout_share:.2f})")
        if agreement < self.min_agreement:
            return PlateVerdict(None, "unread", n, nv, agreement, f"frames disagree ({agreement:.2f})")
        return PlateVerdict(plate, "read", n, nv, agreement)


class PlateOCR:
    """EasyOCR (Apache-2.0) restricted to A-Z0-9, on an upscaled grey plate crop. Optional: PlateNet reads real plates far better."""

    def __init__(self, gpu: bool = False):
        import easyocr

        self.reader = easyocr.Reader(["en"], gpu=gpu, verbose=False)

    def __call__(self, crop: np.ndarray) -> PlateRead | None:
        import cv2

        if crop is None or crop.size == 0 or min(crop.shape[:2]) < 8:
            return None
        h = crop.shape[0]
        if h < 64:
            crop = cv2.resize(crop, None, fx=64 / h, fy=64 / h, interpolation=cv2.INTER_CUBIC)
        grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        res = self.reader.readtext(grey, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", detail=1,
                                   paragraph=False)
        return join_lines(res)


class PlateNet(OnnxModel):
    """fast-plate-ocr (MIT): a small network trained on number plates. Reads one- and two-row plates in one go.

    It has room for 10 characters. On an 11-character plate, or a badly squeezed one, it drops a digit, and format
    repair could then turn a letter into the missing digit. So a read that looks like a plate with three final digits
    is thrown away. Its letters are reliable, so a look-alike swap counts for less than it does with EasyOCR."""

    exact = True
    voter = {"edit_decay": 0.5}  # tuned on seed 7 of scripts/plate_ocr_benchmark.py
    LOST_DIGIT = re.compile(r"^[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{3}$")

    def __call__(self, crop: np.ndarray) -> PlateRead | None:
        import cv2

        if crop is None or crop.size == 0 or min(crop.shape[:2]) < 8:
            return None
        if crop.ndim == 2:
            crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        x = cv2.resize(crop, (128, 64), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
        p = self.run(np.ascontiguousarray(x)[None])[0][0]
        raw = "".join(self.names[int(i)] for i in p.argmax(1)).rstrip("_")
        text = raw.replace("_", "")
        if not text or self.LOST_DIGIT.match(text):
            return None
        return PlateRead(text, float(np.exp(np.log(p.max(1)[:len(raw)]).mean())))


class PlateDetector:
    """One-class plate detector, run on a vehicle crop; returns plate boxes in frame coordinates."""

    def __init__(self, weights: str, imgsz: int = 640, conf: float = 0.35, device: str = "cpu",
                 backend: str = "pytorch"):
        import threading

        from .detector import finder

        self.find = finder(weights, imgsz, device, backend)
        self.lock = threading.Lock()  # shared by the frame loop and the evidence worker
        self.conf = conf

    def __call__(self, frame: np.ndarray, boxes=None) -> list[tuple[tuple[float, float, float, float], float]]:
        import cv2

        regions = boxes or [(0, 0, frame.shape[1], frame.shape[0])]
        out = []
        for x1, y1, x2, y2 in regions:
            x1, y1 = max(0, int(x1)), max(0, int(y1))
            sub = frame[y1:int(y2), x1:int(x2)]
            if sub.size == 0:
                continue
            if sub.ndim == 3:  # trained on grayscale photos: show it grayscale video too
                sub = cv2.cvtColor(cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            with self.lock:
                found = self.find(sub, self.conf, {"plate"})
            out += [((b[0] + x1, b[1] + y1, b[2] + x1, b[3] + y1), float(c)) for _, b, c in found]
        return out


class PlateReader:
    """Per-track plate reading inside the frame loop, on a fixed CPU budget.

    Every `every` frames each vehicle track whose box is at least `min_box_h` px tall is a
    candidate; the `budget` largest (nearest) are read: plate detector on the vehicle crop, the most
    confident plate is OCR'd, and the read goes to that track's PlateVoter.

    With `ocr=None` nothing is read, but the detector still serves to blur plates in the evidence."""

    VEHICLES = {"car", "motorcycle", "bus", "truck"}

    def __init__(self, detector, ocr, every: int = 3, budget: int = 2, min_box_h: float = 40, **voter_kw):
        self.detector, self.ocr = detector, ocr
        self.every, self.budget, self.min_box_h = every, budget, min_box_h
        self.voter_kw = {**getattr(ocr, "voter", {}), **voter_kw}
        self.voters: dict[int, PlateVoter] = {}

    def reset(self) -> None:
        """Forget all vehicles (between videos)."""
        self.voters.clear()

    def update(self, idx: int, frame, tracks) -> None:
        if self.ocr is None or idx % self.every:
            return
        cands = [tr for tr in tracks if tr.stable_cls in self.VEHICLES and tr.box[3] - tr.box[1] >= self.min_box_h]
        cands.sort(key=lambda tr: -(tr.box[3] - tr.box[1]))
        for tr in cands[: self.budget]:
            x1, y1, x2, y2 = tr.box
            mx, my = 0.05 * (x2 - x1), 0.05 * (y2 - y1)
            plates = self.detector(frame, [(x1 - mx, y1 - my, x2 + mx, y2 + my)])
            voter = self.voters.setdefault(tr.id, PlateVoter(**self.voter_kw))
            if not plates:
                voter.add(None)
                continue
            (px1, py1, px2, py2), _ = max(plates, key=lambda p: p[1])
            pw, ph = px2 - px1, py2 - py1
            H, W = frame.shape[:2]
            a, b = max(0, int(px1 - 0.08 * pw)), max(0, int(py1 - 0.12 * ph))
            c, d = min(W, int(px2 + 0.08 * pw)), min(H, int(py2 + 0.12 * ph))
            voter.add(self.ocr(frame[b:d, a:c]))

    def verdict(self, track_id: int) -> PlateVerdict:
        v = self.voters.get(track_id)
        if self.ocr is None:
            return PlateVerdict(None, "unread", 0, 0, 0.0, "plate reading is off")
        return v.verdict() if v else PlateVerdict(None, "unread", 0, 0, 0.0, "plate never in view")


def plate_problem(plate: str) -> str | None:
    """Why a hand-typed plate is not a valid Indian registration, or None if it is.

    Stricter than OCR repair: nothing is swapped, so a label is exactly what was typed. Used to
    validate ground-truth labels (roadwarden/annotations.py and the labelling tool)."""
    p = clean(plate)
    if not PLATE_RE.match(p):
        return "doesn't match LL·DD·LLL·DDDD or the BH series"
    if p[2:4] == "BH" and p[:2].isdigit():
        return "BH-series letters skip I and O" if set(p[8:]) & SERIES_BANNED else None
    if p[:2] not in STATE_CODES:
        return f"'{p[:2]}' is not an Indian state/UT code"
    district = re.match(r"[A-Z]{2}(\d{1,2})", p).group(1)
    if int(district) == 0:
        return "district number can't be 0"
    series = re.match(r"[A-Z]{2}\d{1,2}([A-Z]*)", p).group(1)
    if set(series) & SERIES_BANNED:
        return "series letters skip I and O (did you mean 1 or 0?)"
    return None
