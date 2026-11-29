"""preprocess_image is shared by training and inference, so it must be stable."""
import numpy as np
from PIL import Image

from preprocess import preprocess_image


def _blob_image(size=400, box=(60, 120, 60, 90), ink=0, background=255):
    """A square image with one rectangular 'stroke' of ink."""
    arr = np.full((size, size), background, dtype=np.uint8)
    top, bottom, left, right = box
    arr[top:bottom, left:right] = ink
    return Image.fromarray(arr)


def test_output_shape_and_range():
    out = preprocess_image(_blob_image())
    assert out.shape == (1, 32, 32, 1)
    assert out.dtype == np.float32
    assert 0.0 <= out.min() and out.max() <= 1.0


def test_small_letter_on_big_canvas_fills_the_frame():
    # A small mark in a corner of a 400x400 canvas must not shrink to a dot.
    out = preprocess_image(_blob_image())
    assert (out < 0.5).mean() > 0.10


def test_light_on_dark_input_matches_dark_on_light():
    # A white-on-black image (like raw AHCD) is flipped to the training convention.
    normal = preprocess_image(_blob_image(ink=0, background=255))
    inverted = preprocess_image(_blob_image(ink=255, background=0))
    assert np.abs(normal - inverted).max() < 1e-6


def test_blank_image_does_not_crash():
    out = preprocess_image(Image.new("L", (100, 100), color=255))
    assert out.shape == (1, 32, 32, 1)


def test_accepts_numpy_and_rgb_input():
    rgb = _blob_image().convert("RGB")
    from_pil = preprocess_image(rgb)
    from_numpy = preprocess_image(np.asarray(rgb))
    assert np.allclose(from_pil, from_numpy)
