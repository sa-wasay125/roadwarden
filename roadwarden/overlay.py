"""Drawing helpers: scene calibration and live track overlays."""
from __future__ import annotations

import cv2
import numpy as np

from .config import Scene

COLORS = {
    "car": (255, 180, 0), "truck": (255, 120, 60), "bus": (200, 90, 255),
    "motorcycle": (0, 220, 255), "bicycle": (0, 255, 160), "person": (180, 180, 180),
}
SIGNAL_BGR = {"red": (0, 0, 255), "amber": (0, 190, 255), "green": (0, 200, 0), "unknown": (128, 128, 128)}


def _pts(poly):
    return np.asarray(poly, dtype=np.int32).reshape(-1, 1, 2)


def draw_scene(img, scene: Scene, signal_state: str = "unknown"):
    if scene.stop_line:
        s = scene.stop_line
        col = SIGNAL_BGR.get(signal_state, (255, 255, 255))
        cv2.line(img, tuple(map(int, s.p1)), tuple(map(int, s.p2)), col, 3)
        cv2.circle(img, tuple(map(int, s.approach_point)), 5, col, -1)
        cv2.putText(img, "approach", (int(s.approach_point[0]) + 6, int(s.approach_point[1])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    for lane in scene.lanes:
        cv2.polylines(img, [_pts(lane.polygon)], True, (255, 255, 0), 1, cv2.LINE_AA)
        c = np.mean(np.asarray(lane.polygon), axis=0)
        d = np.asarray(lane.direction, float)
        d = d / (np.linalg.norm(d) or 1) * 40
        cv2.arrowedLine(img, tuple((c - d).astype(int)), tuple((c + d).astype(int)), (255, 255, 0), 2,
                        tipLength=0.35)
        cv2.putText(img, lane.name, tuple(c.astype(int) + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 0), 1, cv2.LINE_AA)
    for z in scene.parking_zones:
        cv2.polylines(img, [_pts(z.polygon)], True, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(img, f"NO PARKING {z.name}", tuple(map(int, z.polygon[0])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
    if scene.speed:
        cv2.polylines(img, [_pts(scene.speed.image_points)], True, (255, 0, 255), 2, cv2.LINE_AA)
    if scene.signal.roi:
        x, y, w, h = map(int, scene.signal.roi)
        cv2.rectangle(img, (x, y), (x + w, y + h), SIGNAL_BGR.get(signal_state), 2)
    cv2.putText(img, f"SIGNAL: {signal_state.upper()}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                SIGNAL_BGR.get(signal_state, (255, 255, 255)), 2, cv2.LINE_AA)
    return img


def draw_tracks(img, tracks, flagged: set[int] | None = None):
    flagged = flagged or set()
    for tr in tracks:
        x1, y1, x2, y2 = map(int, tr.box)
        cls = tr.stable_cls
        col = (0, 0, 255) if tr.id in flagged else COLORS.get(cls, (255, 255, 255))
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        label = f"#{tr.id} {cls}"
        cv2.putText(img, label, (x1, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        trail = [(int(h[1]), int(h[2])) for h in list(tr.history)[-30:]]
        for a, b in zip(trail, trail[1:]):
            cv2.line(img, a, b, col, 1, cv2.LINE_AA)
        px, py = tr.pos
        vx, vy = tr.vel
        cv2.arrowedLine(img, (int(px), int(py)), (int(px + vx * 0.4), int(py + vy * 0.4)), col, 2,
                        tipLength=0.3)
    return img


def draw_hud(img, fps: float, n_tracks: int, frame_idx: int):
    h = img.shape[0]
    cv2.putText(img, f"{fps:5.1f} FPS | tracks {n_tracks} | frame {frame_idx}", (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


LABELS = {"red_light": "RED-LIGHT", "wrong_way": "WRONG-WAY", "triple_riding": "TRIPLE RIDING",
          "illegal_parking": "NO-PARKING", "overspeed": "OVERSPEED", "no_helmet": "NO HELMET"}


def draw_violations(img, violations, tracks):
    """Red banner above each live track that has a confirmed violation, plus a running log."""
    live = {tr.id: tr for tr in tracks}
    by_track: dict[int, list[str]] = {}
    for v in violations:
        by_track.setdefault(v.track_id, []).append(f"{LABELS.get(v.type, v.type)} {v.confidence:.2f}")
    for tid, labels in by_track.items():
        tr = live.get(tid)
        if tr is None:
            continue
        x1, y1 = int(tr.box[0]), int(tr.box[1])
        for i, text in enumerate(labels):
            y = max(16, y1 - 22 - 18 * i)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, y - th - 4), (x1 + tw + 6, y + 3), (0, 0, 220), -1)
            cv2.putText(img, text, (x1 + 3, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                        cv2.LINE_AA)
    for i, v in enumerate(violations[-5:]):
        cv2.putText(img, f"[{v.t:6.1f}s] #{v.track_id} {LABELS.get(v.type, v.type)}",
                    (img.shape[1] - 300, 24 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1,
                    cv2.LINE_AA)
    return img


def draw_metric_grid(img, scene: Scene, step_m: float = 5.0, step_x_m: float | None = 3.5):
    """Project a metric grid from the speed calibration back onto the image.
    If calibration is right, grid squares line up with real lane markings."""
    from .config import homography
    from .speed import metric_grid_lines

    if not scene.speed:
        return img
    H = homography(scene.speed)
    wx = [p[0] for p in scene.speed.world_points]
    wy = [p[1] for p in scene.speed.world_points]
    for line in metric_grid_lines(H, (min(wx), max(wx)), (min(wy), max(wy)), step_m, step_x_m):
        cv2.polylines(img, [_pts(line)], False, (255, 0, 255), 1, cv2.LINE_AA)
    for (ix, iy), (wxp, wyp) in zip(scene.speed.image_points, scene.speed.world_points):
        cv2.circle(img, (int(ix), int(iy)), 5, (255, 0, 255), -1)
        cv2.putText(img, f"({wxp:g},{wyp:g}) m", (int(ix) + 6, int(iy) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 0, 255), 1, cv2.LINE_AA)
    return img
