"""
CleanScan - turn phone photos of paper pages into a straight, clean PDF.

App:           python -m streamlit run cleanscan.py
Command line:  python cleanscan.py page1.jpg page2.jpg -o notes.pdf
"""
import argparse
import io
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

MAX_SIDE = 3000          # larger photos are shrunk to this
WORK_SIDE = 800          # page detection runs on a small copy
STYLES = ["Clean colour", "Black and white", "Grayscale", "Original colour"]
WHOLE_PHOTO = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)


# --------------------------------------------------------------- loading
def load_photo(data: bytes):
    """Bytes -> RGB array, turned the right way up and not too large."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    return np.array(img)


# --------------------------------------------------------- finding a page
def order_corners(points):
    """Return corners as top-left, top-right, bottom-right, bottom-left."""
    p = np.asarray(points, np.float32).reshape(4, 2)
    centre = p.mean(axis=0)
    p = p[np.argsort(np.arctan2(p[:, 1] - centre[1], p[:, 0] - centre[0]))]
    return np.roll(p, -int(p.sum(axis=1).argmin()), axis=0)


def four_corners(contour):
    """Simplify a shape to four corners, or None if it is not page-like."""
    hull = cv2.convexHull(contour)
    length = cv2.arcLength(hull, True)
    for step in np.arange(0.01, 0.09, 0.01):
        quad = cv2.approxPolyDP(hull, step * length, True)
        if len(quad) == 4:
            break
    else:
        return None
    quad = order_corners(quad)
    for i in range(4):
        a, b = quad[i - 1] - quad[i], quad[(i + 1) % 4] - quad[i]
        size = np.linalg.norm(a) * np.linalg.norm(b)
        if size == 0 or abs(float(a @ b)) / size > 0.75:      # about 41 to 139 degrees
            return None
    return quad


def side_support(quad, light, colour):
    """Share of the outline where the paper differs from what is outside it.

    Paper is lighter or less colourful than the surface around it. The weakest
    side counts most, because all four sides of a real page should show this.
    """
    h, w = light.shape
    centre, sides = quad.mean(axis=0), []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        t = np.linspace(0.05, 0.95, 60)[:, None]
        line = a * (1 - t) + b * t
        normal = np.float32([-(b - a)[1], (b - a)[0]]) / max(np.linalg.norm(b - a), 1)
        if normal @ (centre - a) < 0:
            normal = -normal
        inside, outside = [
            (p[:, 1].round().astype(int).clip(0, h - 1), p[:, 0].round().astype(int).clip(0, w - 1))
            for p in (line + 7 * normal, line - 7 * normal)]
        gain = np.maximum(light[inside].astype(int) - light[outside],
                          colour[outside].astype(int) - colour[inside])
        sides.append((gain > 7).mean())
    return 0.5 * min(sides) + 0.5 * float(np.mean(sides))


def find_page(photo):
    """Find the page. Returns (corners as 0-1 fractions, found or not)."""
    h, w = photo.shape[:2]
    scale = WORK_SIDE / max(h, w)
    small = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    light = cv2.medianBlur(lab[..., 0], 7)
    colour = cv2.medianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2HSV)[..., 1], 7)

    kernel = np.ones((5, 5), np.uint8)
    masks = []
    for channel in (light, colour):
        for low, high in ((12, 36), (20, 60), (50, 150)):
            masks.append(cv2.morphologyEx(cv2.Canny(channel, low, high), cv2.MORPH_CLOSE, kernel))
    masks.append(cv2.threshold(light, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1])
    masks.append(cv2.threshold(colour, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1])
    masks += [cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8)) for m in masks[-2:]]

    best, best_score = None, 0.0
    for mask in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=lambda c: -cv2.contourArea(cv2.convexHull(c)))[:6]:
            quad = four_corners(contour)
            if quad is None:
                continue
            area = cv2.contourArea(quad) / (sh * sw)
            on_border = ((quad[:, 0] < 4) | (quad[:, 0] > sw - 5)
                         | (quad[:, 1] < 4) | (quad[:, 1] > sh - 5)).sum()
            if area < 0.12 or on_border >= 3:
                continue
            score = side_support(quad, light, colour) ** 2 * area ** 0.5
            if score > best_score:
                best, best_score = quad, score
    if best is None or side_support(best, light, colour) < 0.55:
        return WHOLE_PHOTO.copy(), False
    return (best / [sw, sh]).astype(np.float32), True


# -------------------------------------------------- straighten and clean
def straighten(photo, corners):
    """Flatten the page inside the four corners into a rectangle."""
    h, w = photo.shape[:2]
    tl, tr, br, bl = src = np.asarray(corners, np.float32) * np.float32([w, h])
    width = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    height = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    width, height = max(width, 20), max(height, 20)
    dst = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    page = cv2.warpPerspective(photo, cv2.getPerspectiveTransform(src, dst),
                               (width, height), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)
    if np.allclose(corners, WHOLE_PHOTO):
        return page
    x, y = width // 140, height // 140          # trim slivers of the desk at the edge
    return page[y:height - y, x:width - x]


def remove_shadows(channel):
    """Divide by the estimated paper brightness, so paper becomes white."""
    h, w = channel.shape
    scale = min(1.0, 600 / max(h, w))
    small = cv2.resize(channel, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    paper = cv2.dilate(small, np.ones((9, 9), np.uint8))
    paper = cv2.GaussianBlur(cv2.medianBlur(paper, 31), (0, 0), 6)
    paper = cv2.resize(paper, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.divide(channel, np.maximum(paper, 1), scale=255)


def clean(page, style="Clean colour", strength=50):
    """Apply one style. Strength (0-100) controls how dark the ink gets."""
    if style == "Original colour":
        return page
    if style == "Clean colour":
        out = cv2.merge([remove_shadows(c) for c in cv2.split(page)])
    else:
        out = remove_shadows(cv2.cvtColor(page, cv2.COLOR_RGB2GRAY))
    if style == "Black and white":
        out = cv2.GaussianBlur(out, (3, 3), 0)
        return np.where(out < 147 + 0.8 * strength, 0, 255).astype(np.uint8)
    dark, white = 20 + 1.2 * strength, 235
    levels = np.clip((np.arange(256) - dark) / (white - dark), 0, 1) * 255
    return cv2.LUT(out, levels.astype(np.uint8))


def make_pdf(pages, size="A4"):
    """Pages (arrays) -> PDF bytes."""
    sheets = []
    for page in pages:
        img = Image.fromarray(page).convert("RGB")
        if size == "A4":
            sheet = (1654, 2339) if img.height >= img.width else (2339, 1654)   # 200 dpi
            paper = Image.new("RGB", sheet, "white")
            img = ImageOps.contain(img, (sheet[0] - 80, sheet[1] - 80), Image.LANCZOS)
            paper.paste(img, ((sheet[0] - img.width) // 2, (sheet[1] - img.height) // 2))
            img = paper
        sheets.append(img)
    out = io.BytesIO()
    sheets[0].save(out, "PDF", save_all=True, append_images=sheets[1:],
                   resolution=200, quality=88)
    return out.getvalue()


def scan(data, style="Clean colour", strength=50):
    """Do everything for one photo. Returns (page, found or not)."""
    photo = load_photo(data)
    corners, found = find_page(photo)
    return clean(straighten(photo, corners), style, strength), found


def draw_outline(photo, corners):
    h, w = photo.shape[:2]
    points = (np.asarray(corners) * [w, h]).round().astype(int)
    out, size = photo.copy(), max(3, max(h, w) // 250)
    cv2.polylines(out, [points.reshape(-1, 1, 2)], True, (22, 163, 74), size, cv2.LINE_AA)
    for x, y in points:
        cv2.circle(out, (int(x), int(y)), size * 3, (22, 163, 74), -1, cv2.LINE_AA)
    return out


# ------------------------------------------------------------------- app
def app():
    import hashlib
    import streamlit as st

    st.set_page_config(page_title="CleanScan", page_icon="📄", layout="wide")
    st.title("CleanScan")
    st.caption("Turn phone photos of paper pages into a straight, clean PDF.")

    load = st.cache_data(show_spinner=False, max_entries=30)(load_photo)
    find = st.cache_data(show_spinner=False, max_entries=30)(find_page)
    saved = st.session_state.setdefault("pages", {})      # corners and rotation per photo

    with st.sidebar:
        style = st.radio("Style", STYLES)
        strength = st.slider("Ink strength", 0, 100, 50, disabled=style == "Original colour",
                             help="Raise it for faint pencil or pen. Lower it if marks look too heavy.")
        size = st.radio("PDF page size", ["A4", "Same as photo"])
        st.caption("Photos are processed in memory. The app does not save them.")

    files = st.file_uploader("Photos of your pages, in order", type=["jpg", "jpeg", "png", "webp"],
                             accept_multiple_files=True)
    items = [(f.name, f.getvalue()) for f in files]
    if not items:
        sample = Path(__file__).with_name("sample_photo.jpg")
        if not (sample.exists() and st.toggle("Try it with a sample photo")):
            st.info("Add one or more photos to begin. Lay the page flat, with all four corners visible.")
            return
        items = [(sample.name, sample.read_bytes())]

    pages = []
    for number, (name, data) in enumerate(items, 1):
        try:
            photo = load(data)
        except Exception:
            st.error(f"{name} could not be opened as an image, so it was skipped.")
            continue
        key = f"{number}-{hashlib.md5(data).hexdigest()[:10]}"
        corners, found = find(photo)
        state = saved.setdefault(key, {"corners": corners.copy(), "turn": 0})
        pages.append((key, name, photo, corners, found, state))
    if not pages:
        return

    index = 0
    if len(pages) > 1:
        index = st.selectbox("Page to check", range(len(pages)),
                             format_func=lambda i: f"{i + 1}. {pages[i][1]}")
    key, name, photo, corners, found, state = pages[index]
    if not found:
        st.warning("The page edge was not found, so the whole photo is used. "
                   "Set the corners below, or retake the photo on a darker surface.")

    left, right = st.columns(2, gap="large")
    with left:
        with st.expander("Adjust the corners and rotation", expanded=not found):
            state["turn"] = st.select_slider("Rotate clockwise", [0, 90, 180, 270],
                                             value=state["turn"], key=f"turn-{key}")
            for i, label in enumerate(["Top left", "Top right", "Bottom right", "Bottom left"]):
                a, b = st.columns(2)
                for axis, (col, side) in enumerate(((a, "across"), (b, "down"))):
                    state["corners"][i, axis] = col.slider(
                        f"{label}, {side} (%)", 0.0, 100.0,
                        round(float(np.clip(state["corners"][i, axis], 0, 1)) * 100, 1), 0.5,
                        key=f"corner-{key}-{i}-{axis}") / 100
        st.image(draw_outline(photo, state["corners"]), caption="Your photo and the page outline",
                 width="stretch")

    def finish(item):
        _, _, photo_, _, _, state_ = item
        page = clean(straighten(photo_, state_["corners"]), style, strength)
        return np.ascontiguousarray(np.rot90(page, -(state_["turn"] // 90)))

    done = [finish(item) for item in pages]
    with right:
        st.download_button(f"Download PDF ({len(done)} page{'s' if len(done) > 1 else ''})",
                           make_pdf(done, size), "cleanscan.pdf", "application/pdf",
                           type="primary", width="stretch")
        png = io.BytesIO()
        Image.fromarray(done[index]).save(png, "PNG")
        st.download_button("Download this page as PNG", png.getvalue(),
                           f"cleanscan-page-{index + 1}.png", "image/png", width="stretch")
        st.image(done[index], caption="Clean page", width="stretch")


def main():
    p = argparse.ArgumentParser(description="Turn photos of pages into one clean PDF")
    p.add_argument("photos", nargs="*", type=Path)
    p.add_argument("-o", "--output", type=Path, default=Path("cleanscan.pdf"))
    p.add_argument("--style", choices=STYLES, default=STYLES[0])
    p.add_argument("--strength", type=int, default=50, help="ink strength, 0 to 100")
    p.add_argument("--size", choices=["A4", "photo"], default="A4")
    args = p.parse_args()
    if not args.photos:
        print("Open the app:  python -m streamlit run cleanscan.py\n"
              "Or make a PDF: python cleanscan.py page1.jpg page2.jpg -o notes.pdf")
        return
    pages = []
    for path in args.photos:
        try:
            page, found = scan(path.read_bytes(), args.style, args.strength)
        except OSError as error:
            sys.exit(f"Could not open {path}: {error}")
        print(f"{path.name}: {'page found' if found else 'page edge not found, used the whole photo'}")
        pages.append(page)
    args.output.write_bytes(make_pdf(pages, args.size))
    print(f"Saved {args.output} ({len(pages)} pages)")


if __name__ == "__main__":
    try:
        from streamlit.runtime import exists as in_streamlit
        running_app = in_streamlit()
    except ImportError:
        running_app = False
    app() if running_app else main()
