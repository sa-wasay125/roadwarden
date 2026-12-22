"""End-to-end pipeline run on a synthetic video with a scripted detector (no model needed)."""
import json

import cv2
import numpy as np

from roadwarden.config import Lane, RuntimeCfg, Scene, SignalCfg, StopLine
from roadwarden.pipeline import run
from roadwarden.tracks import Detection


class ScriptedDetector:
    """A car drives down the frame; returns its box with jitter, like a real detector."""

    def __init__(self, h):
        self.i = 0
        self.rng = np.random.default_rng(0)
        self.h = h

    def __call__(self, frame):
        y = 20 + 4 * self.i
        self.i += 1
        j = self.rng.normal(0, 2, 4)
        box = (100 + j[0], y + j[1], 140 + j[2], y + 30 + j[3])
        return [Detection(1, "car", box, 0.9)], []


def test_pipeline_runs_and_logs(tmp_path):
    src = tmp_path / "v.mp4"
    w, h, n = 320, 240, 40
    vw = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))
    for _ in range(n):
        vw.write(np.full((h, w, 3), 60, np.uint8))
    vw.release()

    scene = Scene(stop_line=StopLine((0, 0.5), (1, 0.5), (0.5, 0.1)),
                  lanes=[Lane("l", [(0, 0), (1, 0), (1, 1), (0, 1)], (0, 1))],
                  signal=SignalCfg(source="schedule", schedule=[(0, 99, "red")], smooth_frames=1))
    out = tmp_path / "out"
    stats = run(str(src), scene, RuntimeCfg(), out, detector=ScriptedDetector(h))
    assert stats.frames == n and len(stats.unique_tracks) == 1
    rows = [json.loads(l) for l in (out / "tracks.jsonl").read_text().splitlines()]
    assert rows[-1]["signal"] == "red"
    # Smoothed velocity ~ 4 px/frame * 20 fps = 80 px/s downward
    assert 60 < rows[-1]["tracks"][0]["vel"][1] < 100
    assert (out / "annotated.mp4").stat().st_size > 0
    assert json.loads((out / "stats.json").read_text())["frames"] == n
