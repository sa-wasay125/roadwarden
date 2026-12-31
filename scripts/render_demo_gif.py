"""Render the README hero animation from the traffic simulator (no real footage, no third-party media).

    python scripts/render_demo_gif.py      # writes docs/assets/demo.gif

What it shows is the real engine at work: noisy simulated detections -> tracking ->
Kalman smoothing -> rules -> SPRT. A car stops correctly at the red light (no alarm),
another jumps it (confirmed), and a bike carries three riders (confirmed).
"""
from __future__ import annotations

import random
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from roadwarden.config import Scene, SignalCfg, StopLine  # noqa: E402
from roadwarden.pipeline import Engine  # noqa: E402
from roadwarden.rules import RedLightRule, TripleRidingRule  # noqa: E402
from roadwarden.sim import Agent, Episode, H, W, detections, path  # noqa: E402
from sprites import stamp  # noqa: E402

FPS, DUR, OUT_W = 25.0, 9.0, 800
SIGNAL = [(0, 3.6, "green"), (3.6, 4.3, "amber"), (4.3, 100, "red")]
BGR = {"green": (90, 200, 60), "amber": (40, 190, 255), "red": (70, 70, 255)}
CAR_COLORS = [4, 1]  # which paint in sprites.CARS
PLAIN = {"red_light": "Jumped the red light", "triple_riding": "3 riders on one bike"}

LINE = 470.0  # stop line; traffic comes DOWN the frame towards the camera, so a box's bottom is the front bumper


def scene() -> Scene:
    return Scene(name="demo", stop_line=StopLine((420, LINE), (1080, LINE), (640, 100), 6.0),
                 signal=SignalCfg(source="schedule", schedule=SIGNAL, smooth_frames=1), normalized=False)


def _down(x, v, t_cross, extra=0.0):
    return path((t_cross - (LINE + 90) / v, x, -90.0 + extra), (t_cross + (H + 340 - LINE) / v, x, H + 340.0 + extra))


def episode(rng) -> Episode:
    # car 1 brakes to a stop with its front bumper 4 px before the line (must NOT fire)
    x, v, stop_y, t_stop, brake = 530, 170, LINE - 4, 6.0, 2.0
    y_b = stop_y - v * brake / 2
    wps = [(t_stop - brake - (y_b + 90) / v, x, -90), (t_stop - brake, x, y_b)]
    wps += [(t_stop - brake + brake * k / 5, x, y_b + (v * brake * k / 5 - v * (brake * k / 5) ** 2 / (2 * brake)))
            for k in range(1, 6)]
    wps.append((DUR + 1, x, stop_y))
    stopper = Agent(1, "car", 88, 185, path(*wps), conf=0.85)
    jumper = Agent(2, "car", 88, 185, _down(970, 130, 6.4), conf=0.85)  # crosses 2.1 s into the red
    bp = _down(750, 150, 3.5)  # bike with 3 riders, crosses on green
    agents = [stopper, jumper, Agent(3, "motorcycle", 61, 150, bp, conf=0.8),
              Agent(4, "bus", 110, 320, _down(530, 170, 1.0), conf=0.85)]  # passes on green (must NOT fire)
    for k, dx in enumerate((-11, 0, 11)):
        def rp(t, dx=dx):
            g = bp(t)
            return None if g is None else (g[0] + dx, g[1] - 24)
        agents.append(Agent(13 + k, "person", 28, 110, rp, conf=0.8))
    return Episode("demo", agents, DUR)


def font(size, bold=False):
    style = "Bold" if bold else "Regular"
    for f in (f"/usr/share/fonts/opentype/inter/Inter-{style}.otf",
              f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf"):
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default(size)


def write(img, items):
    """Draw smooth text: items are (x, y, text, size, bold, BGR colour, anchor)."""
    im = Image.fromarray(img[:, :, ::-1])
    d = ImageDraw.Draw(im)
    for x, y, s, size, bold, col, anchor in items:
        d.text((x, y), s, font=font(size, bold), fill=col[::-1], anchor=anchor)
    img[:] = np.asarray(im)[:, :, ::-1]


def panel(img, x1, y1, x2, y2, col, r=12):
    cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), col, -1)
    cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), col, -1)
    for x in (x1 + r, x2 - r):
        for y in (y1 + r, y2 - r):
            cv2.circle(img, (x, y), r, col, -1, cv2.LINE_AA)


def asphalt(h, w, seed=1) -> np.ndarray:
    noise = np.random.default_rng(seed).normal(0, 2.2, (h, w, 1))
    return np.clip(np.array([66, 61, 57]) + noise, 0, 255).astype(np.uint8)


def background() -> np.ndarray:
    img = asphalt(H, W)
    for x1, x2, kerb in ((0, 406, 406), (1094, W, 1086)):
        cv2.rectangle(img, (x1, 0), (x2, H), (92, 128, 96), -1)  # grass
        cv2.rectangle(img, (kerb, 0), (kerb + 8, H), (176, 180, 182), -1)
    for x in (640, 860):  # lane dashes
        for y in range(0, H, 80):
            if not (LINE - 60 < y < LINE + 90):
                cv2.rectangle(img, (x - 3, y), (x + 3, y + 40), (205, 210, 212), -1)
    for x in range(428, 1080, 44):  # zebra crossing just beyond the stop line
        cv2.rectangle(img, (x, int(LINE) + 22), (x + 24, int(LINE) + 92), (205, 210, 212), -1)
    return img


def draw_vehicle(img, a: Agent, g, color):
    """Traffic comes down the frame, so g is the middle of the front bumper."""
    if a.cls != "person":  # people are drawn as part of their bike
        stamp(img, a.cls, g[0], g[1], a.h, color=color, riders=3, down=True)


def outline(img, a: Agent, g, col):
    x1, y1, x2, y2 = int(g[0] - a.w / 2 - 14), int(g[1] - a.h - 12), int(g[0] + a.w / 2 + 14), int(g[1] + 12)
    for x, sx in ((x1, 1), (x2, -1)):
        for y, sy in ((y1, 1), (y2, -1)):
            cv2.line(img, (x, y), (x + 26 * sx, y), col, 5, cv2.LINE_AA)
            cv2.line(img, (x, y), (x, y + 26 * sy), col, 5, cv2.LINE_AA)


def pill(img, s, cx, y, col, ink=(255, 255, 255)):
    w = int(font(26, True).getlength(s)) + 32
    x, y = int(min(max(8, cx - w / 2), W - w - 8)), int(min(max(8, y), H - 52))
    panel(img, x, y, x + w, y + 44, col, 10)
    write(img, [(x + 16, y + 22, s, 26, True, ink, "lm")])


def signal_head(img, state, since=0.0):
    x, y = 1140, 36
    panel(img, x, y, x + 92, y + 252, (34, 30, 28), 20)
    for i, s in enumerate(("red", "amber", "green")):
        c = (x + 46, y + 48 + 78 * i)
        if s == state:
            glow = img.copy()
            cv2.circle(glow, c, 48, BGR[s], -1, cv2.LINE_AA)
            cv2.addWeighted(glow, 0.25, img, 0.75, 0, img)
        cv2.circle(img, c, 31, BGR[s] if s == state else (62, 58, 56), -1, cv2.LINE_AA)


def evidence_panel(img, bars):
    x0, y0, w, h = 16, 296, 372, 60 + 64 * max(1, len(bars))
    over = img.copy()
    panel(over, x0, y0, x0 + w, y0 + h, (32, 18, 11), 14)
    cv2.addWeighted(over, 0.9, img, 0.1, 0, img)
    t = [(x0 + 20, y0 + 30, "How sure is it?", 24, True, (255, 255, 255), "lm")]
    if not bars:
        t.append((x0 + 20, y0 + 78, "Nothing suspicious", 22, False, (190, 190, 190), "lm"))
    for i, (label, frac, done) in enumerate(bars):
        y, col = y0 + 58 + 64 * i, (80, 80, 255) if done else (60, 200, 255)
        t += [(x0 + 20, y + 14, label, 21, False, (235, 235, 235), "lm"),
              (x0 + w - 20, y + 14, "Flagged" if done else f"{int(max(0, frac) * 100)}%", 21, True, col, "rm")]
        cv2.rectangle(img, (x0 + 20, y + 32), (x0 + w - 20, y + 44), (78, 66, 60), -1)
        cv2.rectangle(img, (x0 + 20, y + 32), (x0 + 20 + int((w - 40) * min(1, max(0, frac))), y + 44), col, -1)
    write(img, t)


def frames(found: list):
    """Yield the drawn frames (12.5 per second). Confirmed violations are added to `found`."""
    rng = random.Random(4)
    ep = episode(rng)
    red, triple = RedLightRule(), TripleRidingRule()
    eng = Engine(scene(), [red, triple], (W, H))
    bg = background()
    bars_hist = {}
    for i in range(int(DUR * FPS)):
        t = i / FPS
        ctx, v = eng.step(i, t, None, detections(ep, t, rng, sigma=3.0, dropout=0.05))
        found += v
        # draw tracks seen in the last 0.5 s, so a single missed detection doesn't make boxes flicker
        live = {tid: tr for tid, tr in eng.store.tracks.items() if t - tr.last_t <= 0.5}
        # evidence bars: pending candidates + confirmed ones
        for tid, st in red.state.items():
            s = st.get("sprt")
            if s is not None:
                bars_hist[("red", tid)] = (PLAIN["red_light"], (s.llr - s.lower) / (s.upper - s.lower), False)
            elif ("red", tid) in bars_hist and tid not in red.fired:
                del bars_hist[("red", tid)]  # discarded: rolled back / stopped at the line
        for tid, st in triple.state.items():
            s = st["sprt"]
            if s.n_pos:
                bars_hist[("tri", tid)] = (PLAIN["triple_riding"], (s.llr - s.lower) / (s.upper - s.lower), False)
        for vv in found:
            k = ("red" if vv.type == "red_light" else "tri", vv.track_id)
            bars_hist[k] = (PLAIN[vv.type], 1.0, True)
        if i % 2:
            continue
        img = bg.copy()
        cv2.line(img, (416, int(LINE)), (1080, int(LINE)), BGR[ctx.signal], 5)
        for k, a in enumerate(ep.agents):
            g = a.path(t)
            if g is not None:
                draw_vehicle(img, a, g, CAR_COLORS[k % 2])
        # name each vehicle from the engine's own tracks: the track whose box sits on it
        said = {vv.track_id: vv.type for vv in found}
        for a in ep.agents:
            g = a.path(t)
            if g is None or a.cls == "person" or g[1] < 60 or g[1] - a.h > H - 40:
                continue
            tr = min((tr for tr in live.values() if tr.stable_cls != "person"), default=None,
                     key=lambda tr: abs(tr.box[0] + tr.box[2] - 2 * g[0]) + abs(tr.box[3] - min(H, g[1])))
            if tr is None or abs(tr.box[0] + tr.box[2] - 2 * g[0]) > 60:
                continue
            top = g[1] - a.h - 64
            y = top if top > 8 else g[1] + 22
            if tr.id in said:
                outline(img, a, g, (80, 80, 255))
                pill(img, PLAIN[said[tr.id]], g[0], y, (60, 60, 225))
            elif ctx.signal == "red" and abs(tr.vel[1]) < 15:
                outline(img, a, g, (110, 220, 110))
                pill(img, "Stopped in time: no alarm", g[0], y, (70, 150, 60))
        signal_head(img, ctx.signal)
        evidence_panel(img, list(bars_hist.values()))
        write(img, [(24, 40, "Simulated traffic", 28, True, (255, 255, 255), "lm")])
        yield img
    yield from [img] * int(FPS / 2 * 2)  # hold the last frame ~2 s


def main():
    tmp, found = Path(tempfile.mkdtemp()), []
    for n, img in enumerate(frames(found)):
        cv2.imwrite(str(tmp / f"f{n:04d}.png"), img)
    out = ROOT / "docs" / "assets" / "demo.gif"
    vf = f"scale={OUT_W}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=full[p];[b][p]paletteuse=dither=bayer:bayer_scale=4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(FPS / 2), "-i", str(tmp / "f%04d.png"),
                    "-vf", vf, str(out)], check=True)
    print(f"{out}  ({out.stat().st_size / 1e6:.2f} MB)  violations: {[(v.type, v.track_id) for v in found]}")


if __name__ == "__main__":
    main()
