"""Label-free comparison of two image groups."""

import json
import math

import cv2
import numpy as np
import pytest
from helpers import textured

from shiftkit import compare

STATISTICS = ("brightness", "contrast", "noise", "sharpness")


def group(offset=0.0, count=6, shape=(64, 48), start=0):
    return [
        np.clip(textured(shape, np.float64, seed=start + i) * 0.8 + offset, 0, 1)
        for i in range(count)
    ]


def test_brightness_and_contrast_match_hand_computed_values():
    # Halves at a and b: mean (a+b)/2, standard deviation |a-b|/2.
    def halves(a, b):
        image = np.full((8, 8), a, np.uint8)
        image[:, 4:] = b
        return image

    report = compare([halves(0, 102), halves(0, 204)], [halves(51, 153), halves(51, 255)])
    assert report.brightness.reference_mean == pytest.approx(0.3)
    assert report.brightness.target_mean == pytest.approx(0.5)
    assert report.brightness.difference == pytest.approx(0.2)
    assert report.contrast.reference_mean == pytest.approx(0.3)
    assert report.contrast.target_mean == pytest.approx(0.3)
    # Brightness per image: 0.2, 0.4 against 0.4, 0.6. Pooled SD is sqrt(0.02).
    assert report.brightness.effect_size == pytest.approx(0.2 / math.sqrt(0.02))


def test_known_brightness_shift_is_detected():
    report = compare(group(), group(offset=0.1, start=100))
    assert report.brightness.difference == pytest.approx(0.1, abs=0.01)
    assert report.brightness.effect_size > 2
    for name in ("contrast", "noise", "sharpness"):
        assert abs(getattr(report, name).difference) < 0.01


def test_identical_groups_report_zero():
    report = compare(group(), group())
    for name in STATISTICS:
        assert getattr(report, name).difference == pytest.approx(0, abs=1e-12)
        assert getattr(report, name).effect_size == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("std", [0.01, 0.05])
def test_noise_estimates_the_true_standard_deviation(std):
    rng = np.random.default_rng(0)
    noisy = [0.5 + rng.normal(0, std, (128, 128)) for _ in range(2)]
    report = compare([np.full((128, 128), 0.5)] * 2, noisy)
    assert report.noise.reference_mean == pytest.approx(0, abs=1e-6)
    assert report.noise.target_mean == pytest.approx(std, rel=0.05)


def test_sharpness_is_the_variance_of_the_laplacian():
    # Period-4 columns 0,0,1,1: the Laplacian alternates 1,-1, so its variance is 1.
    image = np.tile([0.0, 0.0, 1.0, 1.0], (16, 4))
    report = compare([image, image], [np.full((16, 16), 0.5)] * 2)
    # Reflected borders make it 0 in the first and last of the 16 columns.
    assert report.sharpness.reference_mean == pytest.approx(14 / 16, abs=1e-6)
    assert report.sharpness.target_mean == pytest.approx(0, abs=1e-12)


def test_blur_lowers_sharpness():
    sharp = group()
    blurred = [cv2.GaussianBlur(image, (0, 0), 2) for image in sharp]
    assert compare(sharp, blurred).sharpness.effect_size < -2


def test_zero_variance_gives_zero_or_infinite_effect():
    dark, light = [np.full((8, 8), v, np.uint8) for v in (50, 100)]
    report = compare([dark, dark], [light, light])
    assert report.brightness.effect_size == math.inf
    assert compare([light, light], [dark, dark]).brightness.effect_size == -math.inf
    assert report.contrast.effect_size == 0


def test_dtypes_colour_and_files_agree(tmp_path):
    grey = [textured(seed=i) for i in range(3)]
    paths = []
    for i, image in enumerate(grey):
        paths.append(tmp_path / f"{i}.png")
        cv2.imwrite(str(paths[-1]), image)
    colour = [np.stack([image] * 3, axis=-1) for image in grey]
    wide = [image.astype(np.uint16) * 257 for image in grey]
    for other in (paths, colour, wide, (image[..., None] for image in grey)):
        report = compare(grey, other)
        for name in STATISTICS:
            assert getattr(report, name).difference == pytest.approx(0, abs=1e-5)


def test_colour_is_weighted_as_rgb():
    red = np.zeros((8, 8, 3), np.uint8)
    red[..., 0] = 255
    assert compare([red, red], [red, red]).brightness.reference_mean == pytest.approx(0.299)


@pytest.mark.parametrize("count", [0, 1])
def test_each_side_needs_two_images(count):
    with pytest.raises(ValueError, match="reference.*two"):
        compare(group(count=count), group())
    with pytest.raises(ValueError, match="target.*two"):
        compare(group(), group(count=count))


def test_images_too_small_for_the_noise_estimate_raise():
    with pytest.raises(ValueError, match="3x3"):
        compare([np.zeros((2, 8))] * 2, group())


def test_a_path_is_not_an_iterable_of_images():
    with pytest.raises(ValueError, match="iterable of images"):
        compare("folder", group())


def test_different_median_sizes_warn():
    with pytest.warns(UserWarning, match="64x48.*32x48"):
        compare(group(), group(shape=(32, 48)))


def test_same_median_size_does_not_warn():
    # One odd image out of five leaves the median alone; pytest turns warnings to errors.
    compare(group(count=5), group(count=4) + group(count=1, shape=(20, 20)))


def test_print_and_to_dict():
    report = compare(group(), group(offset=0.1))
    text = str(report)
    for word in (*STATISTICS, "effect size", "6"):
        assert word in text
    data = report.to_dict()
    assert json.loads(json.dumps(data)) == data
    assert data["brightness"]["difference"] == report.brightness.difference
    assert data["reference_count"] == 6
    assert type(data["noise"]["effect_size"]) is float
