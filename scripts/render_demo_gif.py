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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from roadwarden.config import Scene, SignalCfg, StopLine  # noqa: E402
from roadwarden.overlay import LABELS, draw_tracks  # noqa: E402
from roadwarden.pipeline import Engine  # noqa: E402
from roadwarden.rules import RedLightRule, TripleRidingRule  # noqa: E402
from roadwarden.sim import Agent, Episode, H, W, detections, path  # noqa: E402

FPS, DUR, OUT_W = 25.0, 10.0, 800
SIGNAL = [(0, 2.5, "green"), (2.5, 4.0, "amber"), (4.0, 100, "red")]
BGR = {"green": (90, 200, 60), "amber": (40, 190, 255), "red": (70, 70, 255)}
CAR_COLORS = [(200, 160, 90), (90, 120, 230)]


LINE = 470.0  # stop line; traffic comes DOWN the frame towards the camera, so a box's bottom is the front bumper


def scene() -> Scene:
    return Scene(name="demo", stop_line=StopLine((200, LINE), (1080, LINE), (640, 100), 6.0),
                 signal=SignalCfg(source="schedule", schedule=SIGNAL, smooth_frames=1), normalized=False)


def _down(x, v, t_cross, extra=0.0):
    return path((t_cross - (LINE + 90) / v, x, -90.0 + extra), (t_cross + (H + 90 - LINE) / v, x, H + 90.0 + extra))


def episode(rng) -> Episode:
    # car 1 brakes to a stop with its front bumper 4 px before the line (must NOT fire)
    x, v, stop_y, t_stop, brake = 470, 170, LINE - 4, 6.0, 2.0
    y_b = stop_y - v * brake / 2
    wps = [(t_stop - brake - (y_b + 90) / v, x, -90), (t_stop - brake, x, y_b)]
    wps += [(t_stop - brake + brake * k / 5, x, y_b + (v * brake * k / 5 - v * (brake * k / 5) ** 2 / (2 * brake)))
            for k in range(1, 6)]
    wps.append((DUR + 1, x, stop_y))
    stopper = Agent(1, "car", 96, 74, path(*wps), conf=0.85)
    jumper = Agent(2, "car", 96, 74, _down(800, 150, 6.4), conf=0.85)  # crosses 2.4 s into the red
    bp = _down(610, 150, 2.4)  # bike with 3 riders, crosses on green
    agents = [stopper, jumper, Agent(3, "motorcycle", 44, 64, bp, conf=0.8)]
    for k, dx in enumerate((-11, 0, 11)):
        def rp(t, dx=dx):
            g = bp(t)
            return None if g is None else (g[0] + dx, g[1] - 12)
        agents.append(Agent(13 + k, "person", 28, 82, rp, conf=0.8))
    return Episode("demo", agents, DUR)


def background() -> np.ndarray:
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (38, 34, 32)
    grad = np.linspace(0, 18, H, dtype=np.float32)[:, None, None]
    img[:] = np.clip(img.astype(np.float32) + grad, 0, 255).astype(np.uint8)
    cv2.rectangle(img, (0, 0), (190, H), (52, 60, 56), -1)  # pavements
    cv2.rectangle(img, (1090, 0), (W, H), (52, 60, 56), -1)
    for x in (200, 1080):
        cv2.line(img, (x, 0), (x, H), (200, 200, 200), 3)
    for x in (420, 640, 860):  # lane dashes
        for y in range(0, H, 60):
            if not (LINE - 30 < y < LINE + 80):
                cv2.line(img, (x, y), (x, y + 30), (170, 170, 170), 3)
    for x in range(215, 1075, 44):  # zebra crossing just beyond the stop line
        cv2.rectangle(img, (x, int(LINE) + 18), (x + 24, int(LINE) + 72), (150, 150, 150), -1)
    return img


def draw_vehicle(img, a: Agent, g, color):
    gx, gy = g
    if a.cls == "car":
        x1, y1, x2, y2 = int(gx - a.w / 2 + 6), int(gy - a.h), int(gx + a.w / 2 - 6), int(gy)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1, cv2.LINE_AA)
        cv2.rectangle(img, (x1 + 10, y2 - 26), (x2 - 10, y2 - 10), (70, 60, 50), -1)  # windscreen (front)
    elif a.cls == "motorcycle":  # seen from above: body, handlebar at the front, three riders in a row
        cv2.rectangle(img, (int(gx - 11), int(gy - a.h)), (int(gx + 11), int(gy)), (150, 150, 150), -1, cv2.LINE_AA)
        cv2.line(img, (int(gx - 22), int(gy - 10)), (int(gx + 22), int(gy - 10)), (210, 210, 210), 4, cv2.LINE_AA)
        for dy in (22, 39, 56):
            cv2.ellipse(img, (int(gx), int(gy - dy)), (15, 9), 0, 0, 360, (90, 130, 190), -1, cv2.LINE_AA)
            cv2.circle(img, (int(gx), int(gy - dy)), 7, (40, 50, 70), -1, cv2.LINE_AA)
    # people are drawn as part of their bike


def signal_head(img, state, since):
    x, y = 1150, 40
    cv2.rectangle(img, (x, y), (x + 64, y + 180), (25, 25, 25), -1)
    for i, s in enumerate(("red", "amber", "green")):
        on = s == state
        cv2.circle(img, (x + 32, y + 32 + 58 * i), 22, BGR[s] if on else (55, 55, 55), -1, cv2.LINE_AA)
    cv2.putText(img, f"{state.upper()}", (x - 4, y + 210), cv2.FONT_HERSHEY_DUPLEX, 0.8, BGR[state], 1, cv2.LINE_AA)
    cv2.putText(img, f"{since:4.1f} s", (x + 2, y + 240), cv2.FONT_HERSHEY_DUPLEX, 0.7, (220, 220, 220), 1, cv2.LINE_AA)


def evidence_panel(img, bars):
    x0, y0, w = 24, H - 40 - 34 * max(1, len(bars)) - 40, 430
    over = img.copy()
    cv2.rectangle(over, (x0 - 12, y0 - 34), (x0 + w + 12, H - 24), (20, 20, 20), -1)
    cv2.addWeighted(over, 0.75, img, 0.25, 0, img)
    cv2.putText(img, "Decision evidence (SPRT)", (x0, y0 - 8), cv2.FONT_HERSHEY_DUPLEX, 0.65, (255, 255, 255), 1,
                cv2.LINE_AA)
    if not bars:
        cv2.putText(img, "no candidates", (x0, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (170, 170, 170), 1, cv2.LINE_AA)
    for i, (label, frac, done) in enumerate(bars):
        y = y0 + 12 + 34 * i
        cv2.putText(img, label, (x0, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
        bx = x0 + 170
        cv2.rectangle(img, (bx, y), (bx + 200, y + 18), (70, 70, 70), -1)
        col = (70, 70, 255) if done else (60, 200, 255)
        cv2.rectangle(img, (bx, y), (bx + int(200 * frac), y + 18), col, -1)
        cv2.putText(img, "CONFIRMED" if done else f"{int(frac * 100)}%", (bx + 208, y + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)


def banner(img, text, x, y):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.7, 1)
    y = max(th + 10, y)
    cv2.rectangle(img, (x, y - th - 10), (x + tw + 12, y + 6), (50, 50, 230), -1)
    cv2.putText(img, text, (x + 6, y), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)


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
                bars_hist[("red", tid)] = (f"#{tid} red-light", (s.llr - s.lower) / (s.upper - s.lower), False)
            elif ("red", tid) in bars_hist and tid not in red.fired:
                del bars_hist[("red", tid)]  # discarded: rolled back / stopped at the line
        for tid, st in triple.state.items():
            s = st["sprt"]
            if s.n_pos:
                bars_hist[("tri", tid)] = (f"#{tid} triple riding", (s.llr - s.lower) / (s.upper - s.lower), False)
        for vv in found:
            k = ("red" if vv.type == "red_light" else "tri", vv.track_id)
            bars_hist[k] = (bars_hist.get(k, ("#%d" % vv.track_id,))[0], 1.0, True)
        if i % 2:
            continue
        img = bg.copy()
        cv2.line(img, (200, int(LINE)), (1080, int(LINE)), BGR[ctx.signal], 5)
        for k, a in enumerate(ep.agents):
            g = a.path(t)
            if g is not None:
                draw_vehicle(img, a, g, CAR_COLORS[k % 2])
        flagged = {vv.track_id for vv in found}
        draw_tracks(img, [tr for tr in live.values() if tr.stable_cls != "person"], flagged)
        for vv in found:
            tr = live.get(vv.track_id)
            if tr is not None:
                banner(img, f"{LABELS[vv.type]}  {vv.confidence:.2f}", int(tr.box[0]), int(tr.box[1]) - 26)
        stop_tr = live.get(1)
        if stop_tr is not None and ctx.signal == "red" and abs(stop_tr.vel[1]) < 15:
            cv2.putText(img, "stopped at line: no alarm", (int(stop_tr.box[0]) - 40, int(stop_tr.box[1]) - 12),
                        cv2.FONT_HERSHEY_DUPLEX, 0.6, (120, 230, 120), 1, cv2.LINE_AA)
        signal_head(img, ctx.signal, t - ctx.signal_since)
        evidence_panel(img, list(bars_hist.values()))
        cv2.putText(img, "RoadWarden  |  simulator view", (20, 34), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1,
                    cv2.LINE_AA)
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
