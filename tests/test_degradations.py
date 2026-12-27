"""Behaviour of each step."""

import numpy as np
import pytest
from helpers import DTYPES, SCALE, textured, unit

from shiftkit import Shift

DEGRADATIONS = (
    "gaussian_noise",
    "poisson_noise",
    "gaussian_blur",
    "motion_blur",
    "contrast",
    "brightness",
    "jpeg",
    "occlusion",
)
CLAHE = ("clahe", {"clip_limit": 2.0, "tile_grid": (4, 4)})
SHAPES = [(64, 48), (64, 48, 1), (64, 48, 3)]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("step", [*((name, 5) for name in DEGRADATIONS), CLAHE], ids=lambda s: s[0])
def test_shape_dtype_and_input_are_preserved(step, shape, dtype):
    image = textured(shape, dtype)
    before = image.copy()
    result = Shift([step], seed=0)(image)
    assert result.shape == shape
    assert result.dtype == dtype
    assert 0 <= result.min() and result.max() <= SCALE[dtype]
    assert not np.shares_memory(result, image)
    assert not np.array_equal(result, before)
    np.testing.assert_array_equal(image, before)


@pytest.mark.parametrize("shape", [(64, 64), (64, 64, 3)])
@pytest.mark.parametrize("name", DEGRADATIONS)
def test_change_rises_with_severity(name, shape):
    image = textured(shape)
    changes = [
        np.abs(unit(Shift([(name, severity)], seed=3)(image)) - unit(image)).mean()
        for severity in range(1, 6)
    ]
    assert changes[0] > 0
    assert all(low < high for low, high in zip(changes, changes[1:], strict=False)), changes


@pytest.mark.parametrize("shape", [(1, 1), (2, 3), (1, 9, 3)])
@pytest.mark.parametrize("step", [*((name, 5) for name in DEGRADATIONS), CLAHE], ids=lambda s: s[0])
def test_tiny_images_work(step, shape):
    assert Shift([step], seed=0)(np.full(shape, 90, np.uint8)).shape == shape


@pytest.mark.parametrize(
    ("severity_step", "explicit"),
    [
        (("gaussian_noise", 3), {"std": 0.04}),
        (("poisson_noise", 3), {"peak": 60}),
        (("gaussian_blur", 3), {"sigma": 1.5}),
        (("motion_blur", 3), {"kernel_size": 15, "angle": 45}),
        (("contrast", 3), {"factor": 0.5}),
        (("brightness", 3), {"factor": 0.7}),
        (("jpeg", 3), {"quality": 30}),
        (("occlusion", 3), {"fraction": 0.10}),
    ],
)
def test_severity_is_shorthand_for_parameters(severity_step, explicit):
    image = textured()
    np.testing.assert_array_equal(
        Shift([severity_step], seed=1)(image), Shift([(severity_step[0], explicit)], seed=1)(image)
    )


def test_gaussian_noise_has_the_requested_spread():
    grey = np.full((200, 200), 0.5)
    noisy = Shift([("gaussian_noise", {"std": 0.05})], seed=0)(grey)
    assert noisy.mean() == pytest.approx(0.5, abs=0.002)
    assert noisy.std() == pytest.approx(0.05, abs=0.002)


def test_poisson_noise_variance_is_signal_over_peak():
    grey = np.full((200, 200), 0.4)
    noisy = Shift([("poisson_noise", {"peak": 100})], seed=0)(grey)
    assert noisy.mean() == pytest.approx(0.4, abs=0.002)
    assert noisy.var() == pytest.approx(0.4 / 100, rel=0.05)


def test_contrast_scales_around_the_image_mean():
    image = np.array([[0.2, 0.4], [0.6, 0.8]])
    result = Shift([("contrast", {"factor": 0.5})])(image)
    np.testing.assert_allclose(result, [[0.35, 0.45], [0.55, 0.65]], atol=1e-6)


def test_contrast_on_uint8_does_not_collapse():
    # The original returned an image filled with 1s here.
    result = Shift([("contrast", {"factor": 0.5})])(np.array([[50, 150]], np.uint8))
    assert result.tolist() == [[75, 125]]


def test_brightness_above_one_clips_at_white():
    result = Shift([("brightness", {"factor": 2})])(np.array([[50, 200]], np.uint8))
    assert result.tolist() == [[100, 255]]


def test_gaussian_blur_kernel_size_limits_the_reach():
    image = np.zeros((21, 21))
    image[10, 10] = 1
    narrow = Shift([("gaussian_blur", {"sigma": 3, "kernel_size": 3})])(image)
    wide = Shift([("gaussian_blur", {"sigma": 3})])(image)
    assert np.count_nonzero(narrow) == 9
    assert np.count_nonzero(wide) > 100


def test_motion_blur_direction():
    # As in the original, the angle turns a line that starts on the main diagonal,
    # so the default of 45 smears horizontally.
    image = np.zeros((21, 21))
    image[10, 10] = 1
    default = Shift([("motion_blur", {"kernel_size": 9})])(image)
    rows, cols = np.nonzero(default > 0.05)
    assert set(rows) == {10} and len(cols) >= 7
    diagonal = Shift([("motion_blur", {"kernel_size": 9, "angle": 0})])(image)
    np.testing.assert_allclose(diagonal[6:15, 6:15], np.eye(9) / 9, atol=1e-6)


def test_jpeg_keeps_channel_order():
    image = np.full((32, 32, 3), (200, 60, 20), np.uint8)
    result = Shift([("jpeg", {"quality": 95})])(image)
    np.testing.assert_allclose(result, image, atol=4)


def test_jpeg_treats_red_and_blue_like_a_standard_encoder():
    # JPEG weights channels unequally, so a swap inside encoding alone would
    # restore the order yet distort the image differently.
    import cv2

    image = textured((32, 32, 3))
    ok, data = cv2.imencode(".jpg", image[..., ::-1].copy(), [cv2.IMWRITE_JPEG_QUALITY, 20])
    assert ok
    expected = cv2.imdecode(data, cv2.IMREAD_COLOR)[..., ::-1]
    np.testing.assert_array_equal(Shift([("jpeg", {"quality": 20})])(image), expected)


@pytest.mark.parametrize("fraction", [0.02, 0.1, 0.25, 0.8, 1.0])
def test_occlusion_is_one_black_rectangle_of_the_requested_area(fraction):
    shift = Shift([("occlusion", {"fraction": fraction})], seed=5)
    corners = set()
    for index in range(20):
        black = shift(np.ones((100, 120, 3)), index=index) == 0
        assert black.mean() == pytest.approx(fraction, abs=0.01)
        rows, cols = np.nonzero(black.all(axis=2))
        box = (np.ptp(rows) + 1) * (np.ptp(cols) + 1)
        assert box == len(rows)  # solid rectangle, all channels
        corners.add((rows.min(), cols.min()))
    assert len(corners) > 5 or fraction > 0.5


def test_clahe_raises_local_contrast_and_keeps_hue():
    flat = np.full((64, 64, 3), (120, 60, 60), np.uint8)
    flat[::2] = (130, 70, 70)
    result = Shift([("clahe", {"clip_limit": 4.0, "tile_grid": (2, 2)})])(flat)
    assert result[..., 0].std() > flat[..., 0].std()
    assert (result[..., 0].astype(int) - result[..., 1]).min() > 30  # still reddish


def test_jpeg_rejects_images_beyond_the_format_limit():
    with pytest.raises(ValueError, match="65500"):
        Shift([("jpeg", 1)])(np.zeros((1, 65501), np.uint8))
    assert Shift([("jpeg", 1)])(np.zeros((1, 65500), np.uint8)).shape == (1, 65500)
