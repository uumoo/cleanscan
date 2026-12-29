"""
Create computer-made "phone photos" with known page corners, then measure how
well CleanScan finds them. Also draws the README pictures.

    python make_demo.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import cleanscan as cs

HERE = Path(__file__).resolve().parent
SURFACES = ["Dark desk", "Wood", "Patterned cloth", "Light desk"]
WORDS = ("image pixel filter edge page light shadow corner camera paper line contrast "
         "noise sample value region object detect smooth sharp colour gray level").split()


def font(size, bold=False):
    names = ["DejaVuSans-Bold.ttf", "arialbd.ttf"] if bold else ["DejaVuSans.ttf", "arial.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def make_page(rng, title="Lecture 4: Edge detection"):
    img = Image.new("RGB", (1000, 1414), (250, 249, 245))
    d = ImageDraw.Draw(img)
    d.text((80, 80), title, font=font(42, True), fill=(25, 35, 60))
    d.line((80, 145, 920, 145), fill=(30, 90, 170), width=4)
    y = 185
    while y < 1300:
        if 620 < y < 660:
            d.rectangle((80, y, 480, y + 250), outline=(40, 40, 40), width=3)
            pts = [(80 + i * 4, y + 200 - 160 / (1 + np.exp(-(i - 50) / 6))) for i in range(100)]
            d.line(pts, fill=(200, 40, 40), width=5)
            d.text((520, y + 60), "An edge is a fast", font=font(27), fill=(40, 40, 40))
            d.text((520, y + 100), "change in brightness.", font=font(27), fill=(40, 40, 40))
            y += 290
            continue
        line = ""
        while d.textlength(line, font=font(25)) < 740:
            line += str(rng.choice(WORDS)) + " "
        d.text((80, y), line, font=font(25), fill=(45, 45, 50))
        y += 44
    return np.array(img)


def make_surface(rng, kind, h, w):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    if kind == "Wood":
        wave = np.sin(x / 38 + 2.2 * np.sin(y / 260) + rng.uniform(0, 6)) * 14
        base = np.dstack([140 + wave, 96 + wave * .8, 60 + wave * .6])
    elif kind == "Patterned cloth":
        check = (((x // 70) + (y // 70)) % 2)[..., None]
        base = check * np.float32([70, 95, 150]) + (1 - check) * np.float32([165, 175, 200])
    elif kind == "Light desk":
        base = np.ones((h, w, 3), np.float32) * np.float32([214, 211, 205])
    else:
        base = np.ones((h, w, 3), np.float32) * np.float32([52, 54, 60])
    return base + rng.normal(0, 5, (h, w, 1))


def make_photo(seed, kind, h=1600, w=1200):
    """Returns (photo, true corners as 0-1 fractions, flat page)."""
    rng = np.random.default_rng(seed)
    page = make_page(rng)
    ph, pw = page.shape[:2]
    size, angle = rng.uniform(.62, .8), np.deg2rad(rng.uniform(-14, 14))
    half = np.float32([[-1, -1.414], [1, -1.414], [1, 1.414], [-1, 1.414]]) * w * size / 2
    half *= min(1, .84 * h / (2 * half[2, 1]))
    turn = np.float32([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    quad = half @ turn.T + [w / 2, h / 2] + rng.uniform(-45, 45, (4, 2))
    quad = np.clip(quad, 12, [w - 13, h - 13]).astype(np.float32)
    m = cv2.getPerspectiveTransform(np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]]), quad)
    warped = cv2.warpPerspective(page, m, (w, h), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), m, (w, h)).astype(np.float32) / 255
    drop = cv2.GaussianBlur(np.roll(mask, (10, 8), (0, 1)), (0, 0), 12)
    scene = make_surface(rng, kind, h, w) * (1 - .35 * drop[..., None])
    scene = scene * (1 - mask[..., None]) + warped * mask[..., None]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    a = rng.uniform(0, 2 * np.pi)
    side = ((x / w - .5) * np.cos(a) + (y / h - .5) * np.sin(a))
    light = .84 + .3 * side - .22 / (1 + np.exp(-(side - rng.uniform(-.1, .2)) * 28))
    scene = scene * light[..., None] * np.float32([1.02, .99, .92])
    scene = cv2.GaussianBlur(scene, (0, 0), 1.0) + rng.normal(0, 4, scene.shape)
    return np.clip(scene, 0, 255).astype(np.uint8), quad / np.float32([w, h]), page


def overlap(a, b, h=1600, w=1200):
    """Shared area divided by total area of two outlines (1 = perfect)."""
    draw = [cv2.fillConvexPoly(np.zeros((h, w), np.uint8),
                               (q * [w, h]).round().astype(np.int32), 1) for q in (a, b)]
    return (draw[0] & draw[1]).sum() / max((draw[0] | draw[1]).sum(), 1)


def benchmark(per_surface=50):
    rows = []
    for s, kind in enumerate(SURFACES):
        good, scores = 0, []
        for i in range(per_surface):
            photo, truth, _ = make_photo(1000 * (s + 1) + i, kind)
            corners, _ = cs.find_page(photo)
            scores.append(overlap(corners, truth))
            good += scores[-1] >= .95
        rows.append((kind, good, per_surface, float(np.median(scores))))
        print(f"{kind}: {good}/{per_surface} found, median overlap {np.median(scores):.3f}")
    return rows


def picture(columns, path, height=760, gap=26, label=46):
    """Put labelled images side by side."""
    tiles = []
    for text, img in columns:
        im = Image.fromarray(img).convert("RGB")
        im = im.resize((round(im.width * height / im.height), height), Image.LANCZOS)
        tiles.append((text, im))
    width = sum(im.width for _, im in tiles) + gap * (len(tiles) + 1)
    out = Image.new("RGB", (width, height + label + 2 * gap), (238, 241, 245))
    d, x = ImageDraw.Draw(out), gap
    for text, im in tiles:
        d.text((x, gap), text, font=font(24, True), fill=(30, 41, 59))
        out.paste(im, (x, gap + label))
        x += im.width + gap
    out.save(path)
    print("Saved", path.name)


if __name__ == "__main__":
    photo, _, _ = make_photo(7, "Wood")
    Image.fromarray(photo).save(HERE / "sample_photo.jpg", quality=90)
    corners, _ = cs.find_page(photo)
    flat = cs.straighten(photo, corners)
    picture([("1. Photo", photo), ("2. Page found", cs.draw_outline(photo, corners)),
             ("3. Straightened", flat), ("4. Cleaned", cs.clean(flat))], HERE / "before_after.png")
    picture([(s, cs.clean(flat, s)) for s in cs.STYLES], HERE / "styles.png")
    if "--pictures" not in sys.argv:
        benchmark()
