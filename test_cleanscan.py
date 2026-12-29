"""Run with: python -m pytest"""
import io

import numpy as np
import pytest
from PIL import Image

import cleanscan as cs
from make_demo import make_photo, overlap


def to_bytes(array, kind="PNG", **options):
    out = io.BytesIO()
    Image.fromarray(array).save(out, kind, **options)
    return out.getvalue()


@pytest.mark.parametrize("surface", ["Dark desk", "Wood"])
def test_page_is_found(surface):
    photo, truth, _ = make_photo(3, surface)
    corners, found = cs.find_page(photo)
    assert found
    assert overlap(corners, truth) > 0.95


def test_empty_photo_uses_whole_image():
    corners, found = cs.find_page(np.full((900, 700, 3), 128, np.uint8))
    assert not found
    assert np.array_equal(corners, cs.WHOLE_PHOTO)


def test_corners_are_put_in_order():
    right = np.float32([[10, 10], [90, 12], [88, 120], [8, 118]])
    for order in ([2, 0, 3, 1], [3, 2, 1, 0], [1, 3, 0, 2]):
        assert np.array_equal(cs.order_corners(right[order]), right)


def test_shadow_is_removed():
    page = np.tile(np.linspace(110, 240, 600).astype(np.uint8), (800, 1))
    page = np.dstack([page] * 3)
    assert cs.clean(page).min() > 240


@pytest.mark.parametrize("style", cs.STYLES)
def test_every_style_keeps_the_size(style):
    page = np.full((300, 200, 3), 200, np.uint8)
    assert cs.clean(page, style).shape[:2] == (300, 200)


def test_black_and_white_has_two_values():
    photo, _, page = make_photo(1, "Wood")
    assert set(np.unique(cs.clean(page, "Black and white"))) == {0, 255}


def test_sideways_phone_photo_is_turned():
    exif = Image.Exif()
    exif[0x0112] = 6
    data = to_bytes(np.zeros((100, 200, 3), np.uint8), "JPEG", exif=exif)
    assert cs.load_photo(data).shape[:2] == (200, 100)


@pytest.mark.parametrize("size", ["A4", "photo"])
def test_pdf_has_every_page(size):
    pdf = cs.make_pdf([np.full((300, 200, 3), 255, np.uint8), np.zeros((200, 300), np.uint8)], size)
    assert pdf.startswith(b"%PDF")
    assert pdf.count(b"/Type /Page\n") + pdf.count(b"/Type /Page ") + pdf.count(b"/Type /Page/") == 2
