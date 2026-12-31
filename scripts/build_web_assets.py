"""Drawings for the web demo's full test (docs/test.js), and its sample photo.

    python scripts/build_web_assets.py path/to/person-bicycle-car-detection.mp4

The vehicles are drawn by sprites.py. The photo is one frame of Intel IoT DevKit's clip (CC BY 4.0), cropped and enlarged,
with an invented number plate drawn over the real one."""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sprites import art

PHOTO = (46.25, (100, 90, 340, 330), [(184, 289), (220, 287.4), (220.4, 298.8), (184.6, 300.6)])  # time, crop, plate corners
ASSETS = Path(__file__).resolve().parents[1] / "docs/assets"
# order matters: docs/test.js picks them by position. (kind, colour, riders, facing the camera, bare heads)
LIST = [("car", c, 0, True, ()) for c in range(6)] + [("bus", 1, 0, True, ()), ("truck", 0, 0, True, ())] + [
    ("motorcycle", 1, 1, True, ()), ("motorcycle", 2, 1, True, (0,)), ("motorcycle", 5, 2, True, ()), ("motorcycle", 0, 2, True, (1,)),
    ("motorcycle", 4, 3, True, ()), ("motorcycle", 3, 1, False, ()), ("car", 2, 0, False, ())]


def sprites():
    ims = [art(*a) for a in LIST]
    ims = [im.resize((im.width // 2, im.height // 2), Image.LANCZOS) for im in ims]
    sheet = Image.new("RGBA", (sum(i.width for i in ims), max(i.height for i in ims)))
    x = 0
    for im in ims:
        sheet.paste(im, (x, 0))
        x += im.width
    sheet.quantize(256, method=Image.Quantize.FASTOCTREE).save(ASSETS / "sprites.png", optimize=True)
    print("sprites", [(i.width, i.height) for i in ims], (ASSETS / "sprites.png").stat().st_size)


def photo(video: str, t: float, crop, quad, text="MH12AB1234", scale=4):
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    frame = cap.read()[1]
    x0, y0, x1, y1 = crop
    im = cv2.resize(frame[y0:y1, x0:x1], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    plate = Image.new("RGB", (520, 130), (240, 240, 236))
    d = ImageDraw.Draw(plate)
    d.rounded_rectangle((4, 4, 515, 125), 14, outline=(20, 20, 20), width=5)
    font = next(f for f in ("/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
                            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf") if Path(f).exists())
    size = next(s for s in range(110, 20, -2) if ImageFont.truetype(font, s).getlength(text) < 470)
    d.text((260, 66), text, font=ImageFont.truetype(font, size), fill=(16, 16, 16), anchor="mm")
    p = cv2.GaussianBlur(np.asarray(plate)[:, :, ::-1], (0, 0), 1.5)
    dst = ((np.array(quad) - (x0, y0)) * scale).astype(np.float32)
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [520, 0], [520, 130], [0, 130]]), dst)
    big = (im.shape[1], im.shape[0])
    mask = cv2.GaussianBlur(cv2.warpPerspective(np.ones((130, 520), np.float32), M, big, flags=cv2.INTER_AREA), (0, 0), .8)[..., None]
    im = (im * (1 - mask) + cv2.warpPerspective(p, M, big, flags=cv2.INTER_AREA) * mask).astype(np.uint8)
    cv2.imwrite(str(ASSETS / "plate_sample.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    sprites()
    if len(sys.argv) > 1:
        photo(sys.argv[1], *PHOTO)
