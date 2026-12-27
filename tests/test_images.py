"""Input validation, value ranges and file loading, through the public API."""

import cv2
import numpy as np
import pytest
from helpers import textured

from shiftkit import Shift

IDENTITY = Shift([("brightness", {"factor": 1.0})])
HALF = Shift([("brightness", {"factor": 0.5})])


@pytest.mark.parametrize(
    ("dtype", "values", "halved"),
    [
        (np.uint8, [0, 1, 3, 100, 255], [0, 0, 2, 50, 128]),
        (np.uint16, [0, 100, 255, 1000, 65535], [0, 50, 128, 500, 32768]),
        (np.float32, [0, 0.25, 0.5, 0.75, 1], [0, 0.125, 0.25, 0.375, 0.5]),
        (np.float64, [0, 0.25, 0.5, 0.75, 1], [0, 0.125, 0.25, 0.375, 0.5]),
    ],
)
def test_range_comes_from_dtype_and_integers_are_rounded(dtype, values, halved):
    result = HALF(np.array([values], dtype=dtype))
    # A 1-level slack only where the exact answer is a tie (x.5).
    np.testing.assert_allclose(result, [halved], atol=1 if dtype in (np.uint8, np.uint16) else 0)
    assert result.dtype == dtype


def test_nearly_black_uint8_is_treated_as_0_255():
    image = np.zeros((32, 32), np.uint8)
    image[::2] = 1  # max() == 1: the original code took this for 0-1 data
    noisy = Shift([("gaussian_noise", {"std": 0.1})], seed=0)(image)
    assert noisy.max() > 10
    assert Shift([("contrast", {"factor": 0.5})])(image).max() <= 1
    assert Shift([("jpeg", {"quality": 90})])(image).max() <= 3


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_every_integer_level_survives_the_round_trip(dtype):
    top = np.iinfo(dtype).max
    image = np.arange(top + 1, dtype=dtype).reshape(16, -1)
    np.testing.assert_array_equal(IDENTITY(image), image)


@pytest.mark.parametrize("order", ["fortran", "flipped", "readonly"])
def test_unusual_memory_layouts(order):
    image = textured((40, 30, 3))
    variant = {
        "fortran": np.asfortranarray(image),
        "flipped": image[::-1, :, ::-1][::-1, :, ::-1],
        "readonly": image.copy(),
    }[order]
    variant.flags.writeable = False
    shift = Shift([("gaussian_blur", 2), ("jpeg", 1), ("occlusion", 3)], seed=0)
    np.testing.assert_array_equal(shift(variant), shift(image))


@pytest.mark.parametrize(
    ("image", "message"),
    [
        (np.full((4, 4), 1.5), "0-1"),
        (np.full((4, 4), -0.1, np.float32), "0-1"),
        (np.full((4, 4), np.inf), "0-1"),
        (np.array([[0.5, np.nan]]), "NaN"),
        (np.zeros((4, 4, 4), np.uint8), "shape"),
        (np.zeros((4, 4, 2), np.uint8), "shape"),
        (np.zeros(4, np.uint8), "shape"),
        (np.zeros((1, 4, 4, 3), np.uint8), "shape"),
        (np.zeros((0, 4), np.uint8), "shape"),
        (np.zeros((4, 4), np.int32), "dtype"),
        (np.zeros((4, 4), bool), "dtype"),
        (np.zeros((4, 4), np.float16), "dtype"),
        ([[0, 1], [1, 0]], "array or a file path"),
        (None, "array or a file path"),
    ],
)
def test_invalid_images_raise(image, message):
    with pytest.raises(ValueError, match=message):
        IDENTITY(image)


def test_unreadable_files_raise(tmp_path):
    text = tmp_path / "notes.png"
    text.write_text("not an image")
    empty = tmp_path / "empty.png"
    empty.touch()
    for path in (text, empty, tmp_path / "missing.png", tmp_path):
        with pytest.raises(ValueError, match="read"):
            IDENTITY(path)


def test_file_with_alpha_channel_raises(tmp_path):
    path = tmp_path / "rgba.png"
    cv2.imwrite(str(path), np.zeros((4, 4, 4), np.uint8))
    with pytest.raises(ValueError, match="shape"):
        IDENTITY(path)


@pytest.mark.parametrize("as_type", [str, lambda path: path])
def test_colour_files_load_as_rgb(tmp_path, as_type):
    path = tmp_path / "red.png"
    cv2.imwrite(str(path), np.full((8, 8, 3), (10, 20, 200), np.uint8))  # BGR on disk
    result = IDENTITY(as_type(path))
    assert result[0, 0].tolist() == [200, 20, 10]


@pytest.mark.parametrize(
    ("name", "dtype"), [("a.png", np.uint8), ("a.png", np.uint16), ("a.tiff", np.float32)]
)
def test_files_keep_their_stored_dtype(tmp_path, name, dtype):
    image = textured((20, 30), dtype)
    cv2.imwrite(str(tmp_path / name), image)
    result = IDENTITY(tmp_path / name)
    assert result.dtype == dtype
    np.testing.assert_array_equal(result, image)
