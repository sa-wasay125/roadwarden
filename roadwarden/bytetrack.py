"""ByteTrack, written for RoadWarden from the paper (Zhang et al., ECCV 2022): numpy and scipy only.

The idea: match confident boxes to tracks first, then use the *low*-confidence boxes that are left to keep
tracks alive through partial occlusion, instead of throwing them away. Each track predicts its next box with
a constant-velocity Kalman filter over (centre x, centre y, aspect ratio, height).
"""
from __future__ import annotations

import numpy as np

TENTATIVE, ACTIVE, LOST = 0, 1, 2
F = np.eye(8) + np.diag(np.ones(4), 4)  # position += velocity, one frame at a time
POS, VEL = 1 / 20, 1 / 160  # noise relative to the object's height


def _z(b):
    w, h = b[2] - b[0], max(b[3] - b[1], 1e-6)
    return np.array([b[0] + w / 2, b[1] + h / 2, w / h, h])


class _Track:
    def __init__(self, tid, box, score, cls, frame, state):
        self.id, self.state, self.start, self.seen = tid, state, frame, frame
        self.x = np.r_[_z(box), np.zeros(4)]
        h = self.x[3]
        self.P = np.diag(np.square([2 * POS * h, 2 * POS * h, 1e-2, 2 * POS * h, 10 * VEL * h, 10 * VEL * h, 1e-5, 10 * VEL * h]))
        self.score, self.cls, self.idx = score, cls, -1

    def predict(self):
        if self.state != ACTIVE:
            self.x[7] = 0  # hidden: keep moving, but stop growing or shrinking
        h = self.x[3]
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + np.diag(np.square([POS * h, POS * h, 1e-2, POS * h, VEL * h, VEL * h, 1e-5, VEL * h]))

    def update(self, box, score, cls, frame, idx):
        h = self.x[3]
        S = self.P[:4, :4] + np.diag(np.square([POS * h, POS * h, 1e-1, POS * h]))
        K = np.linalg.solve(S, self.P[:4]).T
        self.x = self.x + K @ (_z(box) - self.x[:4])
        self.P = self.P - K @ S @ K.T
        self.score, self.cls, self.seen, self.idx, self.state = score, cls, frame, idx, ACTIVE

    @property
    def box(self):
        cx, cy, a, h = self.x[:4]
        return np.array([cx - a * h / 2, cy - h / 2, cx + a * h / 2, cy + h / 2])


def iou_matrix(a, b):
    a, b = np.reshape(a, (-1, 1, 4)), np.reshape(b, (1, -1, 4))
    wh = np.clip(np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]), 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area = lambda q: np.clip(q[..., 2] - q[..., 0], 0, None) * np.clip(q[..., 3] - q[..., 1], 0, None)  # noqa: E731
    return inter / np.maximum(area(a) + area(b) - inter, 1e-9)


def _match(cost, limit):
    """Best one-to-one pairs with cost <= limit; leaving two things unmatched costs `limit`."""
    from scipy.optimize import linear_sum_assignment

    n, m = cost.shape
    if not n or not m:
        return [], list(range(n)), list(range(m))
    big = np.full((n + m, n + m), limit / 2.0)
    big[n:, m:] = 0
    big[:n, :m] = np.where(cost <= limit, cost, 1e6)
    pairs = [(i, j) for i, j in zip(*linear_sum_assignment(big)) if i < n and j < m]
    return pairs, sorted(set(range(n)) - {i for i, _ in pairs}), sorted(set(range(m)) - {j for _, j in pairs})


class ByteTrack:
    def __init__(self, track_high_thresh=0.25, track_low_thresh=0.1, new_track_thresh=0.25, track_buffer=30,
                 match_thresh=0.8, fuse_score=True, **_):
        self.high, self.low, self.new = track_high_thresh, track_low_thresh, new_track_thresh
        self.buffer, self.match, self.fuse = track_buffer, match_thresh, fuse_score
        self.tracks: list[_Track] = []
        self.frame = self.next_id = 0

    def update(self, boxes, scores, classes) -> list[_Track]:
        """One frame. Returns the tracks seen in it; `track.idx` is the index of the matched input box."""
        self.frame += 1
        boxes, scores = np.reshape(np.asarray(boxes, float), (-1, 4)), np.asarray(scores, float)
        for t in self.tracks:
            t.predict()

        def associate(tracks, idx, limit, fuse):
            cost = 1 - iou_matrix([t.box for t in tracks], boxes[idx])
            if fuse:  # prefer confident boxes
                cost = 1 - (1 - cost) * scores[idx]
            pairs, ut, ud = _match(cost, limit)
            for i, j in pairs:
                k = idx[j]
                tracks[i].update(boxes[k], float(scores[k]), classes[k], self.frame, k)
            return [tracks[i] for i in ut], [idx[j] for j in ud]

        sure = [i for i in range(len(boxes)) if scores[i] >= self.high]
        weak = [i for i in range(len(boxes)) if self.low < scores[i] < self.high]
        known = [t for t in self.tracks if t.state != TENTATIVE]
        rest, sure = associate(known, sure, self.match, self.fuse)
        rest, _ = associate([t for t in rest if t.state == ACTIVE], weak, 0.5, False)
        for t in rest:
            t.state = LOST
        unproven, sure = associate([t for t in self.tracks if t.state == TENTATIVE], sure, 0.7, self.fuse)
        dead = {id(t) for t in unproven} | {id(t) for t in self.tracks if t.state == LOST and self.frame - t.seen > self.buffer}
        self.tracks = [t for t in self.tracks if id(t) not in dead]
        for k in sure:
            if scores[k] >= self.new:
                self.next_id += 1  # shown from its second frame on, except at the very start
                t = _Track(self.next_id, boxes[k], float(scores[k]), classes[k], self.frame,
                           ACTIVE if self.frame == 1 else TENTATIVE)
                t.idx = k
                self.tracks.append(t)
        self._drop_duplicates()
        return [t for t in self.tracks if t.state == ACTIVE and t.seen == self.frame]

    def _drop_duplicates(self):
        """A visible and a hidden track on the same spot are one object: keep the older one."""
        act = [t for t in self.tracks if t.state == ACTIVE]
        lost = [t for t in self.tracks if t.state == LOST]
        if not act or not lost:
            return
        dup = set()
        for i, j in zip(*np.where(iou_matrix([t.box for t in act], [t.box for t in lost]) > 0.85)):
            a, b = act[i], lost[j]
            dup.add(id(b if a.seen - a.start > b.seen - b.start else a))
        self.tracks = [t for t in self.tracks if id(t) not in dup]
