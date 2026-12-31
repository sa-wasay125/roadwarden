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
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import render_demo_gif as demo  # noqa: E402
from ablation import variant  # noqa: E402
from roadwarden import traffic  # noqa: E402
from sprites import stamp  # noqa: E402

VW, VH, FPS = 1920, 1080, 25
BG, INK, DIM, SKY, RED, GREEN = (11, 18, 32), (234, 241, 251), (163, 180, 204), (124, 196, 255), (255, 90, 90), (74, 222, 128)
PANEL = (22, 35, 60)
SEED, SIM_S, SPEED = 2046, 60, 3
NAMES = {"red_light": "red light", "wrong_way": "wrong way", "triple_riding": "triple riding", "illegal_parking": "no parking"}


font = demo.font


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


# The comparison view: the simulator's road, narrower and taller so vehicles are big enough to recognise
PW, PH, KX = 620, 860, 620 / 1130
KY = PH / traffic.H
LENGTH = {"car": 58, "motorcycle": 50, "bus": 108, "truck": 92}  # as long as the gaps in a queue allow, in simulator px


def px(x):
    return (x - 150) * KX


def road():
    im = demo.asphalt(PH, PW)
    grass = (92, 128, 96)
    cv2.rectangle(im, (0, 0), (int(px(178)), PH), grass, -1)
    cv2.rectangle(im, (int(px(992)), 0), (PW, PH), grass, -1)
    bay = (int(px(1060)), int(60 * KY), int(px(1275)), int(715 * KY))
    cv2.rectangle(im, bay[:2], bay[2:], (74, 66, 92), -1)
    for y in range(bay[1] - 120, bay[3], 34):  # hatching: no parking here
        cv2.line(im, (bay[0], y + 118), (bay[2], y), (96, 84, 150), 3, cv2.LINE_AA)
    im[:bay[1], bay[0]:], im[bay[3]:, bay[0]:] = grass, grass
    cv2.rectangle(im, bay[:2], bay[2:], (90, 90, 230), 3)
    for x in (178, 992):
        cv2.line(im, (int(px(x)), 0), (int(px(x)), PH), (176, 180, 182), 5)
    for x in (282, 400, 540, 680, 820):
        for y in range(0, PH, 64):
            cv2.rectangle(im, (int(px(x)) - 1, y), (int(px(x)) + 1, y + 32), (190, 196, 198), -1)
    demo.write(im, [((bay[0] + bay[2]) // 2, 26, "No parking", 20, True, (255, 255, 255), "mm")])
    return im


def journeys(tracked):
    """Smooth path of each vehicle for drawing: {id: (class, riders, first frame, xs, ys, facing down)}.

    Only the drawing is smoothed. The rules saw the jittery boxes."""
    raw, riders = {}, {}
    for i, frame in enumerate(tracked):
        for a, det in frame:
            x1, y1, x2, _ = det.box
            if a > 0:
                raw.setdefault(a, []).append((i, det.cls, (x1 + x2) / 2, y1))
            elif a < 0:
                riders.setdefault(-a // 10, set()).add(-a % 10)
    out = {}
    for a, r in raw.items():
        if len(r) < 10:
            continue
        cls = max({c for _, c, *_ in r}, key=[c for _, c, *_ in r].count)
        f = np.array([q[0] for q in r])
        at = np.arange(f[0], f[-1] + 1)
        xs, ys = (np.interp(at, f, [q[k] + o for q in r]) for k, o in ((2, 0), (3, traffic.SIZE.get(cls, (0, 70))[1])))
        parked = np.median(xs) > 1050

        def smooth(v):
            v = np.pad(v, 12, mode="reflect", reflect_type="odd")
            v = np.median(np.lib.stride_tricks.sliding_window_view(v, 9), axis=1)
            k = np.hanning(19)[1:-1]
            return np.convolve(v, k / k.sum(), "valid")

        xs, ys = (np.full(len(at), np.median(v)) for v in (xs, ys)) if parked else (smooth(xs), smooth(ys))
        start = f[0]
        if not parked and len(ys) > 12:  # carry on at the same speed until it is out of view
            n, v0, v1 = 60, (ys[10] - ys[0]) / 10, (ys[-1] - ys[-11]) / 10
            before, after = min(n, int(f[0])), np.arange(1, n + 1)
            ys = np.concatenate([ys[0] - v0 * np.arange(before, 0, -1), ys, ys[-1] + v1 * after])
            xs = np.concatenate([np.full(before, xs[0]), xs, np.full(n, xs[-1])])
            start -= before
        out[a] = (cls, max(1, len(riders.get(a, ()))), start, xs, ys, not parked and ys[-1] - ys[0] > 60)
    return out


def compare():
    clip = traffic.make_clip(SEED, SIM_S)
    tracked = traffic.track_clip(clip)
    truth = {(g.type, g.agent) for g in clip.truth}
    runs = {}
    for name, o in (("naive", {"naive": True}), ("full", {})):
        with variant(o) as (rules, margin):
            found = traffic.run_clip(clip, tracked, rules, traffic.junction_scene(SIM_S, margin))
        runs[name] = [(v.frame_idx, v.type, a, (v.type, a) in truth) for v, a in found]
    base, ways = road(), journeys(tracked)

    def view(i, events):
        im = base.copy()
        sig, _ = traffic.signal_at(i / traffic.FPS)
        ly = int(traffic.LINE_Y * KY)
        cv2.line(im, (int(px(182)), ly), (int(px(988)), ly), demo.BGR[sig], 7)
        recent = {a: (t, ok) for f, t, a, ok in events if 0 <= i - f <= 75}
        tags = []
        for a, (cls, riders, start, xs, ys, down) in ways.items():
            k = i - start
            if not 0 <= k < len(xs) or cls not in LENGTH:
                continue
            n = int(LENGTH[cls] * KY)
            x1, y1, x2, y2 = stamp(im, cls, px(xs[k]), ys[k] * KY, n, color=a, riders=min(3, riders), down=down)
            if a in recent and y2 > 0 and y1 < PH:
                t, ok = recent[a]
                tags.append((x1, y1, x2, y2, NAMES[t], (70, 150, 60) if ok else (60, 60, 225)))
        text_items, used = [], []
        for x1, y1, x2, y2, s, col in tags:
            cv2.rectangle(im, (int(x1) - 6, int(y1) - 6), (int(x2) + 6, int(y2) + 6), col, 4, cv2.LINE_AA)
            w = int(font(22, True).getlength(s)) + 18
            x, y = int(min(max(4, (x1 + x2 - w) / 2), PW - w - 4)), int(max(4, y1 - 40))
            while any(abs(y - v) < 32 and x < u + uw and u < x + w for u, v, uw in used):
                y += 33
            used.append((x, y, w))
            demo.panel(im, x, y, x + w, y + 32, col, 7)
            text_items.append((x + 9, y + 16, s, 22, True, (255, 255, 255), "lm"))
        demo.write(im, text_items)
        return Image.fromarray(im[:, :, ::-1])

    for i in range(0, SIM_S * traffic.FPS, SPEED):
        def f(im, d):
            text(d, (50, 40), "The same minute of traffic, judged two ways", 50, bold=True)
            for x, key, name in ((50, "naive", "Simple rules,\nframe by frame"), (980, "full", "RoadWarden")):
                ev = [e for e in runs[key] if e[0] <= i]
                good = sum(e[3] for e in ev)
                bad = len(ev) - good
                im.paste(view(i, runs[key]), (x, 140))
                cx = x + PW + 28
                text(d, (cx, 150), name, 34, SKY if key == "full" else INK, True)
                text(d, (cx, 330), str(bad), 150, RED if bad else INK, True)
                text(d, (cx + 4, 510), "false alarms", 36, DIM)
                text(d, (cx, 640), str(good), 150, GREEN, True)
                text(d, (cx + 4, 820), "real offences", 36, DIM)
            text(d, (50, 1022), f"Red box: false alarm.  Green box: real offence.  Simulated traffic, {SPEED}x speed.", 28, DIM)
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
            text(d, (232, 1012), "The meter fills as evidence builds up. The car that stops in time is left alone.", 32, DIM)
        a = np.asarray(card(f))
        yield a
        yield a


def plates():
    def f(im, d):
        text(d, (160, 130), "A wrong plate fines an innocent person", 60, bold=True)
        for y, name, v, col in ((330, "Most confident frame", 21.7, RED), (560, "RoadWarden, voting across frames", 0, GREEN)):
            text(d, (160, y), name, 38, DIM)
            d.rounded_rectangle((160, y + 66, 160 + int(1400 * v / 25) + 4, y + 146), 6, fill=col)
            text(d, (184 + int(1400 * v / 25), y + 76), f"{v:g}%", 48, bold=True)
        text(d, (160, 830), "Vehicles given a wrong plate. When frames disagree, RoadWarden says \"unread\"\n(29% here) and a person looks. 300 vehicles, computer-drawn plates.", 36, DIM)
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
