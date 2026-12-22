"""Video I/O: timestamped frame reader and an H.264 writer (via ffmpeg when available)."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2


class VideoSource:
    def __init__(self, src: str | int, stride: int = 1):
        self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"cannot open video source: {src}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
        self.stride = max(1, stride)

    def __iter__(self):
        """Yield (frame_idx, t_seconds, frame). Time is derived from the frame index
        so it is exact and monotonic (container timestamps can be unreliable)."""
        idx = 0
        while True:
            ok, frame = self.cap.read()
            if not ok:
                break
            if idx % self.stride == 0:
                yield idx, idx / self.fps, frame
            idx += 1
        self.cap.release()


def first_frame(src: str):
    cap = cv2.VideoCapture(src)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise FileNotFoundError(f"cannot read first frame of {src}")
    return frame


class H264Writer:
    """Writes frames through an ffmpeg pipe (libx264, browser-playable).
    Falls back to OpenCV mp4v if ffmpeg is missing."""

    def __init__(self, path: str | Path, fps: float, size: tuple[int, int]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        w, h = size
        self.proc = None
        self.cv = None
        if shutil.which("ffmpeg"):
            self.proc = subprocess.Popen(
                ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", f"{w}x{h}", "-r", f"{fps:.3f}", "-i", "-", "-c:v", "libx264",
                 "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart", str(self.path)],
                stdin=subprocess.PIPE)
        else:
            self.cv = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    def write(self, frame):
        if self.proc:
            self.proc.stdin.write(frame.tobytes())
        else:
            self.cv.write(frame)

    def close(self):
        if self.proc:
            self.proc.stdin.close()
            self.proc.wait()
        elif self.cv:
            self.cv.release()
