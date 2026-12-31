"""Top-down vehicle drawings for the demo animation and video. All drawn here: no third-party artwork."""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

GLASS, DARK, LAMP, TAIL = (38, 50, 66), (28, 30, 36), (255, 244, 200), (214, 40, 44)
CARS = [(222, 226, 232), (58, 120, 196), (196, 62, 56), (70, 76, 88), (236, 178, 60), (76, 148, 116)]
SHIRTS = [(238, 128, 60), (72, 160, 220), (150, 104, 200)]
HELMETS = [(245, 245, 245), (40, 44, 54), (205, 50, 50)]
SHAPE = {"car": (200, 420), "motorcycle": (130, 320), "bus": (240, 700), "truck": (230, 620)}  # width, length


def _tint(c, k):
    return tuple(int(max(0, min(255, v * k))) for v in c)


def _car(d, c):
    for y in (70, 290):  # wheels
        for x in (0, 178):
            d.rounded_rectangle((x, y, x + 22, y + 70), 8, fill=DARK)
    d.rounded_rectangle((8, 4, 192, 416), 58, fill=c)
    d.rounded_rectangle((26, 18, 174, 110), 40, fill=_tint(c, 1.08))  # bonnet
    d.polygon([(26, 150), (174, 150), (156, 196), (44, 196)], fill=GLASS)
    d.polygon([(44, 318), (156, 318), (170, 356), (30, 356)], fill=GLASS)
    d.polygon([(20, 160), (36, 200), (36, 312), (20, 346)], fill=GLASS)
    d.polygon([(180, 160), (164, 200), (164, 312), (180, 346)], fill=GLASS)
    d.rounded_rectangle((44, 200, 156, 314), 16, fill=_tint(c, 0.93))
    for x in (-2, 184):  # mirrors
        d.ellipse((x, 140, x + 18, 166), fill=_tint(c, 0.75))
    for x in (26, 138):
        d.rounded_rectangle((x, 8, x + 36, 26), 8, fill=LAMP)
        d.rounded_rectangle((x, 398, x + 36, 412), 6, fill=TAIL)


def _bike(d, c, riders):
    d.rounded_rectangle((54, 4, 76, 84), 10, fill=DARK)
    d.rounded_rectangle((52, 238, 78, 316), 10, fill=DARK)
    d.rounded_rectangle((46, 66, 84, 280), 18, fill=c)
    d.ellipse((50, 36, 80, 58), fill=LAMP)
    d.line((14, 92, 116, 92), fill=(190, 194, 200), width=9)
    for x in (4, 102):
        d.rounded_rectangle((x, 84, x + 24, 100), 6, fill=DARK)
    d.rounded_rectangle((50, 298, 80, 310), 4, fill=TAIL)
    for k in reversed(range(riders)):  # the driver is drawn last, on top
        y = 142 + 58 * k
        shirt = SHIRTS[k]
        if k == 0:
            for x0, x1 in ((28, 20), (102, 110)):
                d.line((x0, y, x1, 96), fill=_tint(shirt, 0.85), width=18)
        d.ellipse((14, y - 26, 116, y + 28), fill=shirt)
        d.ellipse((39, y - 28, 91, y + 24), fill=_tint(HELMETS[k], 0.8))
        d.ellipse((42, y - 26, 88, y + 20), fill=HELMETS[k])
        d.arc((44, y - 26, 86, y + 14), 200, 340, fill=(20, 24, 32), width=8)


def _bus(d, c):
    for y in (90, 540):
        for x in (0, 218):
            d.rounded_rectangle((x, y, x + 22, y + 80), 8, fill=DARK)
    d.rounded_rectangle((8, 4, 232, 696), 30, fill=c)
    d.rounded_rectangle((26, 18, 214, 60), 14, fill=GLASS)
    d.rounded_rectangle((34, 78, 206, 676), 18, fill=_tint(c, 1.1))
    for y in (130, 470):
        d.rounded_rectangle((74, y, 166, y + 110), 12, fill=(222, 226, 230), outline=(170, 176, 184), width=5)
    for y in (300, 370):
        d.rounded_rectangle((92, y, 148, y + 40), 8, fill=_tint(c, 0.8))
    for x in (22, 188):
        d.rounded_rectangle((x, 6, x + 30, 18), 5, fill=LAMP)
        d.rounded_rectangle((x, 684, x + 30, 694), 4, fill=TAIL)


def _truck(d, c):
    for y in (60, 420, 510):
        for x in (0, 208):
            d.rounded_rectangle((x, y, x + 22, y + 74), 8, fill=DARK)
    d.rounded_rectangle((14, 4, 216, 150), 28, fill=c)
    d.rounded_rectangle((32, 30, 198, 72), 12, fill=GLASS)
    d.rounded_rectangle((6, 164, 224, 614), 8, fill=(206, 200, 186))
    for y in range(204, 600, 50):
        d.line((14, y, 216, y), fill=(176, 170, 156), width=7)
    for x in (26, 174):
        d.rounded_rectangle((x, 6, x + 30, 20), 5, fill=LAMP)
        d.rounded_rectangle((x, 602, x + 30, 613), 4, fill=TAIL)


@lru_cache(maxsize=256)
def sprite(kind: str, color: int, riders: int, length: int, down: bool) -> np.ndarray:
    """Premultiplied BGRA picture, `length` px long, with room around it for the shadow."""
    w, h = SHAPE[kind]
    pad = 40
    art = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d, c = ImageDraw.Draw(layer), CARS[color % len(CARS)]
    if kind == "car":
        _car(d, c)
    elif kind == "motorcycle":
        _bike(d, c, riders)
    elif kind == "bus":
        _bus(d, (206, 74, 60) if color % 2 else (52, 128, 190))
    else:
        _truck(d, (232, 150, 48) if color % 2 else (60, 110, 170))
    if down:
        layer = layer.transpose(Image.ROTATE_180)
    alpha = layer.getchannel("A")
    shadow = Image.new("L", art.size, 0)
    shadow.paste(alpha.point(lambda v: v * 110 // 255), (pad + 12, pad + 14))
    art.putalpha(shadow.filter(ImageFilter.GaussianBlur(11)))
    art.alpha_composite(layer, (pad, pad))
    s = length / h
    art = art.resize((max(1, round(art.width * s)), max(1, round(art.height * s))), Image.LANCZOS)
    a = np.asarray(art).astype(np.float32)
    al = a[..., 3:] / 255
    return np.dstack([a[..., 2::-1] * al, al])


def stamp(img: np.ndarray, kind: str, cx: float, front_y: float, length: int, *, color=0, riders=1, down=False) -> tuple:
    """Draw a vehicle with its front bumper at front_y. Returns its box (x1, y1, x2, y2)."""
    s = sprite(kind, color, riders, length, down)
    w = SHAPE[kind][0] * length / SHAPE[kind][1]
    y1 = front_y - length if down else front_y
    x, y = cx - s.shape[1] / 2, y1 + length / 2 - s.shape[0] / 2
    x0, y0 = int(np.floor(x)), int(np.floor(y))
    m = np.float32([[1, 0, x - x0], [0, 1, y - y0]])  # sub-pixel placement keeps slow movement smooth
    s = cv2.warpAffine(s, m, (s.shape[1] + 1, s.shape[0] + 1), flags=cv2.INTER_LINEAR)
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(img.shape[1], x0 + s.shape[1]), min(img.shape[0], y0 + s.shape[0])
    if X0 < X1 and Y0 < Y1:
        p = s[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
        roi = img[Y0:Y1, X0:X1]
        roi[:] = np.clip(p[..., :3] + roi * (1 - p[..., 3:]), 0, 255).astype(np.uint8)
    return cx - w / 2, y1, cx + w / 2, y1 + length
