"""Presets, including agreement with the original study code."""

import legacy_simulator
import numpy as np
import pytest
from helpers import DTYPES, textured

from shiftkit import Shift

PRESETS = ("xray-clean", "xray-moderate", "xray-heavy")
LEGACY = legacy_simulator.DomainSimulator


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(64, 48), (64, 48, 1), (64, 48, 3)])
@pytest.mark.parametrize("name", PRESETS)
def test_shape_dtype_and_input_are_preserved(name, shape, dtype):
    image = textured(shape, dtype)
    before = image.copy()
    result = Shift.preset(name, seed=0)(image)
    assert (result.shape, result.dtype) == (shape, dtype)
    assert not np.array_equal(result, before)
    np.testing.assert_array_equal(image, before)


def test_unknown_preset_lists_valid_names():
    with pytest.raises(ValueError, match="'xray'.*xray-clean.*xray-heavy.*xray-moderate"):
        Shift.preset("xray")


def test_preset_seed_is_used():
    image = textured()
    a, b = (Shift.preset("xray-heavy", seed=s)(image) for s in (1, 1))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, Shift.preset("xray-heavy", seed=2)(image))


def test_clean_matches_the_original_exactly():
    image = textured((224, 224))
    np.testing.assert_array_equal(
        Shift.preset("xray-clean")(image), LEGACY.create_clean_domain(image)
    )


@pytest.mark.parametrize(
    ("name", "legacy", "scale"),
    [
        ("xray-moderate", LEGACY.create_degraded_domain, 1),
        ("xray-heavy", LEGACY.create_heavy_degraded_domain, 255),  # returns 0-1 floats
    ],
)
def test_degraded_presets_match_the_original_statistics(name, legacy, scale):
    np.random.seed(0)  # noqa: NPY002  the original uses the global state
    image = textured((224, 224))
    expected = legacy(image).astype(np.float64) * scale
    result = Shift.preset(name, seed=0)(image).astype(np.float64)
    assert result.mean() == pytest.approx(expected.mean(), abs=3)
    assert result.std() == pytest.approx(expected.std(), abs=3)
