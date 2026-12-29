"""Evidence capture: a pre/post-roll H.264 clip and a snapshot for every confirmed violation.

Violations are confirmed after they happen (the SPRT needs a few frames), so the last
`buffer_s` seconds of frames are kept in memory as JPEG, with every track's box. A clip runs
from `preroll_s` before the violation moment to `postroll_s` after confirmation. Faces and
other plates are blurred before anything is written (see privacy.py).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .helmet import head_box
from .privacy import anonymize, inside, merge_people
from .video import H264Writer


@dataclass
class BufFrame:
    idx: int
    t: float
    jpeg: bytes
    people: list  # [(track_id, box)]
    boxes: dict  # track_id -> box, every live track

    def image(self) -> np.ndarray:
        return cv2.imdecode(np.frombuffer(self.jpeg, np.uint8), cv2.IMREAD_COLOR)


@dataclass
class Capture:
    violation: object
    key: str
    end_t: float
    frames: list = field(default_factory=list)
    files: list = field(default_factory=list)
    frame_range: tuple = (None, None)
    plates_blurred: bool = False


BAR = 28  # caption bar height (even, for H.264)
LABELS = {"red_light": "RED LIGHT", "wrong_way": "WRONG WAY", "triple_riding": "TRIPLE RIDING",
          "no_helmet": "NO HELMET", "illegal_parking": "ILLEGAL PARKING", "overspeed": "OVERSPEED"}


class EvidenceRecorder:
    def __init__(self, out_dir: str | Path, fps: float, preroll_s: float = 3.0, postroll_s: float = 3.0,
                 buffer_s: float = 12.0, privacy: bool = True, plate_detector=None, jpeg_quality: int = 90,
                 person_sweep=None):
        self.dir = Path(out_dir) / "evidence"
        self.fps, self.pre, self.post = fps, preroll_s, postroll_s
        self.buf: deque[BufFrame] = deque(maxlen=max(2, int(buffer_s * fps)))
        self.privacy, self.plate_detector, self.q = privacy, plate_detector, jpeg_quality
        self.person_sweep = person_sweep
        from datetime import datetime, timezone

        self.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")  # reruns never overwrite evidence
        self.open: list[Capture] = []
        self.done: list[Capture] = []
        # clips are rendered on a worker thread so blurring and encoding never stall the frame loop
        from concurrent.futures import ThreadPoolExecutor

        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="evidence")
        self.jobs = []
        self.n = 0

    def push(self, idx: int, t: float, frame: np.ndarray, dets, tracks, found) -> None:
        ok, enc = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.q])
        bf = BufFrame(idx, t, enc.tobytes(), [(d.track_id, d.box) for d in dets if d.cls == "person"],
                      {tr.id: tr.box for tr in tracks} | {d.track_id: d.box for d in dets})
        self.buf.append(bf)
        for c in self.open:
            c.frames.append(bf)
        for v in found:
            self.n += 1
            key = f"{self.run_id}_{self.n:03d}_{v.type}_t{v.t:07.2f}".replace(".", "_")
            c = Capture(v, key, t + self.post, [f for f in self.buf if f.t >= v.t - self.pre])
            self.open.append(c)
        still = []
        for c in self.open:
            if t >= c.end_t:
                self.jobs.append(self.pool.submit(self._write, c))
            else:
                still.append(c)
        self.open = still

    def close(self) -> list[Capture]:
        """Write captures still waiting for post-roll (the video ended)."""
        for c in self.open:
            self.jobs.append(self.pool.submit(self._write, c))
        self.open = []
        for j in self.jobs:
            j.result()  # re-raise any error from the worker
        self.pool.shutdown()
        return sorted(self.done, key=lambda c: c.key)

    # ---------------------------------------------------------------- writing
    def _vehicle_id(self, v) -> int:
        return v.details.get("bike_track_id", v.track_id)

    @staticmethod
    def _keep_heads(v) -> set:
        return {v.track_id} if v.type == "no_helmet" else set()

    SWEEP_EVERY = 3  # people move little in a few frames: sweep every 3rd, carry boxes in between

    def _people(self, c: Capture) -> list[list]:
        """Everyone to blur on each frame: [(track_id or None, box), ...].

        Sweep results are matched to tracked people on the very frame that was swept, so ids stay
        right however fast someone moves. Frames in between add people from the swept frames either
        side (box enlarged): the untracked ones, and tracked ones the tracker lost for a moment."""
        n = len(c.frames)
        if self.person_sweep is None:
            return [f.people for f in c.frames]
        keys = sorted(set(range(0, n, self.SWEEP_EVERY)) | {n - 1})
        keep = self._keep_heads(c.violation)
        full = {}
        for k in keys:
            people = merge_people(c.frames[k].people, self.person_sweep(c.frames[k].image()))
            # a second, partial box on the offender must not hide the head that is the evidence
            own = [head_box(b) for tid, b in people if tid in keep]
            full[k] = [(tid, b) for tid, b in people
                       if tid is not None or not any(inside(head_box(b), o) for o in own)]

        def grow(b, g=0.15):
            w, h = b[2] - b[0], b[3] - b[1]
            return (b[0] - g * w, b[1] - g * h, b[2] + g * w, b[3] + g * h)

        out = []
        for i, f in enumerate(c.frames):
            if i in full:
                out.append(full[i])
                continue
            here = {tid for tid, _ in f.people}
            near = (max(k for k in keys if k < i), min(k for k in keys if k > i))
            out.append(f.people + [(tid, grow(b)) for k in near for tid, b in full[k] if tid not in here])
        return out

    def _render(self, c: Capture, f: BufFrame, is_moment: bool = False, people=()) -> np.ndarray:
        v = c.violation
        img = f.image()
        if self.privacy:
            keep_heads = self._keep_heads(v)
            vbox = f.boxes.get(self._vehicle_id(v))
            plates = []
            if self.plate_detector is not None:
                plates = [b for b, _ in self.plate_detector(img)]
                c.plates_blurred = True
            img = anonymize(img, people, plates, keep_heads, vbox)
        for tid in {v.track_id, self._vehicle_id(v)}:
            b = f.boxes.get(tid)
            if b is not None:
                x1, y1, x2, y2 = map(int, b)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 230), 2)
        label = f"{LABELS.get(v.type, v.type)}  #{v.track_id}  t={f.t:6.2f}s" + ("  [moment]" if is_moment else "")
        # caption in a bar above the picture, never over it: evidence pixels stay uncovered
        img = cv2.copyMakeBorder(img, BAR, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))
        cv2.putText(img, label, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return img

    def _write(self, c: Capture) -> None:
        if not c.frames:
            return
        d = self.dir / c.key
        d.mkdir(parents=True, exist_ok=True)
        h, w = c.frames[0].image().shape[:2]
        writer = H264Writer(d / "clip.mp4", self.fps, (w, h + BAR))
        # snapshot: the frame closest to the violation moment in which the offender is visible
        seen = [f for f in c.frames if c.violation.track_id in f.boxes] or c.frames
        moment = min(seen, key=lambda f: abs(f.t - c.violation.t))
        for f, people in zip(c.frames, self._people(c)):
            img = self._render(c, f, f is moment, people)
            writer.write(img)
            if f is moment:
                cv2.imwrite(str(d / "snapshot.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        writer.close()
        c.files = [d / "clip.mp4", d / "snapshot.jpg"]
        c.frame_range = (c.frames[0].idx, c.frames[-1].idx)
        c.frames = []  # free memory
        self.done.append(c)
