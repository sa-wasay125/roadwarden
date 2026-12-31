"""Render the one-minute demo video: the real rules on simulated traffic, with captions and no sound.

    python scripts/render_video.py          # writes docs/assets/roadwarden_demo.mp4

No real footage and no third-party media. Every number on screen comes from docs/results/.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import render_demo_gif as demo  # noqa: E402
from ablation import variant  # noqa: E402
from roadwarden import traffic  # noqa: E402

VW, VH, FPS = 1920, 1080, 25
BG, INK, DIM, SKY, RED, GREEN = (11, 18, 32), (234, 241, 251), (163, 180, 204), (124, 196, 255), (255, 90, 90), (74, 222, 128)
PANEL = (22, 35, 60)
SEED, SIM_S, SPEED = 2046, 60, 3
NAMES = {"red_light": "red light", "wrong_way": "wrong way", "triple_riding": "triple riding", "illegal_parking": "parking"}


def font(size, bold=False):
    style = "Bold" if bold else "Regular"
    for f in (f"/usr/share/fonts/opentype/inter/Inter-{style}.otf",
              f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf"):
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default(size)


def card(draw=None):
    im = Image.new("RGB", (VW, VH), BG)
    d = ImageDraw.Draw(im)
    if draw:
        draw(im, d)
    return im


def text(d, xy, s, size, color=INK, bold=False, anchor="la", **k):
    d.multiline_text(xy, s, font=font(size, bold), fill=color, anchor=anchor, spacing=size * 0.35, **k)


def hold(im, seconds):
    a = np.asarray(im)
    for _ in range(int(seconds * FPS)):
        yield a


def title():
    def f(im, d):
        text(d, (160, 370), "RoadWarden", 150, bold=True)
        text(d, (168, 570), "Traffic-violation detection that would rather\nstay silent than be wrong.", 54, DIM)
        text(d, (168, 960), "Simulated traffic, real decision code", 32, SKY)
    yield from hold(card(f), 4)


def road():
    im = np.full((traffic.H, traffic.W, 3), (32, 26, 22), np.uint8)
    cv2.rectangle(im, (180, 0), (990, traffic.H), (52, 46, 42), -1)
    cv2.rectangle(im, (1060, 60), (1275, 715), (48, 40, 60), -1)
    for x in (180, 990):
        cv2.line(im, (x, 0), (x, traffic.H), (190, 190, 190), 3)
    for x in (400, 540, 680, 820):
        for y in range(0, traffic.H, 60):
            cv2.line(im, (x, y), (x, y + 28), (120, 116, 112), 2)
    cv2.putText(im, "NO PARKING", (1076, 48), cv2.FONT_HERSHEY_DUPLEX, 0.8, (190, 180, 210), 1, cv2.LINE_AA)
    return im


def compare():
    clip = traffic.make_clip(SEED, SIM_S)
    tracked = traffic.track_clip(clip)
    truth = {(g.type, g.agent) for g in clip.truth}
    runs = {}
    for name, o in (("naive", {"naive": True}), ("full", {})):
        with variant(o) as (rules, margin):
            found = traffic.run_clip(clip, tracked, rules, traffic.junction_scene(SIM_S, margin))
        runs[name] = [(v.frame_idx, v.type, a, (v.type, a) in truth) for v, a in found]
    base = road()
    pw, ph = 900, 506

    def panel(i, events):
        im = base.copy()
        sig, _ = traffic.signal_at(i / traffic.FPS)
        cv2.line(im, (180, int(traffic.LINE_Y)), (990, int(traffic.LINE_Y)), demo.BGR[sig], 7)
        recent = {a: (t, ok) for f, t, a, ok in events if 0 <= i - f <= 75}
        for a, det in tracked[i]:
            x1, y1, x2, y2 = map(int, det.box)
            if det.cls == "person":
                cv2.circle(im, ((x1 + x2) // 2, y1 + 14), 9, (120, 190, 235), -1, cv2.LINE_AA)
                continue
            col = (165, 135, 90) if a not in recent else (90, 220, 90) if recent[a][1] else (80, 80, 255)
            cv2.rectangle(im, (x1, y1), (x2, y2), col, -1, cv2.LINE_AA)
        for a, det in tracked[i]:
            if a in recent and det.cls != "person":
                t, ok = recent[a]
                s, col = NAMES[t], (90, 220, 90) if ok else (80, 80, 255)
                (tw, th), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_DUPLEX, 0.85, 1)
                x, y = int(min(det.box[0], traffic.W - tw - 14)), int(max(th + 14, det.box[1] - 8))
                cv2.rectangle(im, (x, y - th - 10), (x + tw + 12, y + 8), col, -1)
                cv2.putText(im, s, (x + 6, y), cv2.FONT_HERSHEY_DUPLEX, 0.85, (15, 15, 15), 1, cv2.LINE_AA)
        im = cv2.resize(im, (pw, ph), interpolation=cv2.INTER_AREA)
        return Image.fromarray(im[:, :, ::-1])

    for i in range(0, SIM_S * traffic.FPS, SPEED):
        def f(im, d):
            text(d, (50, 56), "The same minute of traffic, judged two ways", 52, bold=True)
            for x, key, name in ((50, "naive", "Simple rules, frame by frame"), (970, "full", "RoadWarden")):
                ev = [e for e in runs[key] if e[0] <= i]
                good = sum(e[3] for e in ev)
                text(d, (x, 158), name, 36, SKY if key == "full" else DIM, True)
                im.paste(panel(i, runs[key]), (x, 220))
                text(d, (x, 760), str(len(ev) - good), 120, RED if len(ev) > good else INK, True)
                text(d, (x + 200, 806), "false alarms", 40, DIM)
                text(d, (x + 520, 760), str(good), 120, GREEN, True)
                text(d, (x + 680, 806), "real", 40, DIM)
            text(d, (50, 985), f"Red label: false alarm. Green label: real offence. Simulated traffic, {SPEED}x speed.", 30, DIM)
        yield np.asarray(card(f))
    def f(im, d):
        text(d, (160, 170), "Across 36 minutes", 60, DIM)
        text(d, (160, 300), "1,334", 230, RED, True)
        text(d, (170, 580), "false alarms from\nsimple rules", 46, DIM)
        text(d, (1040, 300), "1", 230, GREEN, True)
        text(d, (1050, 580), "false alarm from\nRoadWarden", 46, DIM)
        text(d, (160, 860), "All 238 real offences found. Simulated traffic: this tests the decisions,\nnot how well a camera sees.", 38)
    yield from hold(card(f), 5)


def evidence():
    found = []
    for fr in demo.frames(found):
        def f(im, d):
            text(d, (50, 50), "It waits until the evidence is strong enough", 52, bold=True)
            im.paste(Image.fromarray(cv2.resize(fr, (1456, 819), interpolation=cv2.INTER_CUBIC)[:, :, ::-1]), (232, 170))
            text(d, (232, 1012), "Three on a bike: flagged. Stops at the line: left alone. Jumps the red: flagged.", 32, DIM)
        a = np.asarray(card(f))
        yield a
        yield a


def plates():
    def f(im, d):
        text(d, (160, 130), "A wrong plate fines an innocent person", 60, bold=True)
        for y, name, v, col in ((330, "Most confident frame", 48.3, RED), (560, "RoadWarden, voting across frames", 3.0, GREEN)):
            text(d, (160, y), name, 38, DIM)
            d.rounded_rectangle((160, y + 66, 160 + int(1400 * v / 50), y + 146), 6, fill=col)
            text(d, (184 + int(1400 * v / 50), y + 76), f"{v:g}%", 48, bold=True)
        text(d, (160, 830), "Vehicles given a wrong plate. When frames disagree, RoadWarden says \"unread\"\nand a person looks. 300 vehicles, computer-drawn plates.", 36, DIM)
    yield from hold(card(f), 6)


def review():
    shot = Image.open(ROOT / "docs/assets/control_room.png").convert("RGB")
    s = 1180 / shot.width
    shot = shot.resize((1180, int(shot.height * s)), Image.LANCZOS).crop((0, 0, 1180, min(860, int(shot.height * s))))

    def f(im, d):
        im.paste(shot, (690, 110))
        text(d, (80, 330), "A person\ndecides", 92, bold=True)
        text(d, (84, 600), "Every case is approved\nor rejected by a reviewer.\nIt never issues a fine.", 38, DIM)
    yield from hold(card(f), 5)


def tamper():
    tmp = Path(tempfile.mkdtemp())
    subprocess.run([sys.executable, str(ROOT / "scripts/make_demo_run.py"), "--out", str(tmp), "--runs", "1"],
                   check=True, capture_output=True)
    run = next(p.parent for p in tmp.rglob("ledger.jsonl"))
    verify = lambda: subprocess.run([sys.executable, "-m", "roadwarden.cli", "verify", run.name], cwd=run.parent,  # noqa: E731
                                    env={**__import__("os").environ, "PYTHONPATH": str(ROOT)},
                                    capture_output=True, text=True).stdout.strip()
    before = verify()
    snap = next(run.rglob("snapshot.jpg"))
    snap.write_bytes(snap.read_bytes() + b"x")  # one extra byte
    after = verify()
    shutil.rmtree(tmp)
    print(before, "\n--\n", after)
    import textwrap
    wrap = lambda s: "\n".join(w for ln in s.splitlines() for w in textwrap.wrap(ln.strip(), 88))  # noqa: E731

    def f(im, d):
        text(d, (160, 110), "Change one byte of evidence, and it shows", 60, bold=True)
        for y, h, out, col in ((260, 230, before, GREEN), (560, 330, after, RED)):
            d.rounded_rectangle((160, y, 1760, y + h), 14, fill=PANEL)
            text(d, (200, y + 32), "$ roadwarden verify " + run.name, 32, SKY)
            text(d, (200, y + 96), wrap(out), 32, col)
        text(d, (160, 940), "Every clip and photo is hashed into a chained record.", 36, DIM)
    yield from hold(card(f), 6)


def results():
    def f(im, d):
        text(d, (160, 120), "On real photos of Indian traffic", 60, bold=True)
        for x, n, s in ((160, "93%", "of motorcycles found\n194 of 208, in 150 unseen photos"), (1000, "96.2%", "helmet or no helmet correct\n399 heads in 195 unseen photos")):
            text(d, (x, 300), n, 190, SKY, True)
            text(d, (x + 8, 540), s, 42, DIM)
        text(d, (160, 790), "Still to come: accuracy on real junction video.", 46, bold=True)
        text(d, (160, 870), "Runs on an ordinary CPU, about 17 frames per second.", 38, DIM)
    yield from hold(card(f), 6)


def end():
    def f(im, d):
        text(d, (160, 300), "Try it in your browser", 100, bold=True)
        text(d, (164, 480), "sa-wasay125.github.io/roadwarden", 60, SKY)
        text(d, (164, 640), "Code and dataset", 44, DIM)
        text(d, (164, 710), "github.com/sa-wasay125/roadwarden", 60, SKY)
    yield from hold(card(f), 5)


def main():
    out = ROOT / "docs/assets/roadwarden_demo.mp4"
    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{VW}x{VH}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "24",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    prev, n = None, 0
    for scene in (title, compare, evidence, plates, review, tamper, results, end):
        for k, a in enumerate(scene()):
            if prev is not None and k < 8:  # short fade between scenes
                w = (k + 1) / 9
                b = cv2.addWeighted(a, w, prev, 1 - w, 0)
            else:
                b = a
            ff.stdin.write(b.tobytes())
            n += 1
        prev = a
    ff.stdin.close()
    if ff.wait():
        raise SystemExit("ffmpeg failed")
    print(f"{out}: {n / FPS:.0f} s, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
