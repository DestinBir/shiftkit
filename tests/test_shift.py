"""Pipelines: ordering, randomness, laziness and validation."""

import pickle
from itertools import count

import numpy as np
import pytest
from helpers import textured

from shiftkit import Shift

NOISE = ("gaussian_noise", {"std": 0.05})


def test_steps_run_in_order():
    image = np.array([[0.4, 0.8]])
    brighten, flatten = ("brightness", {"factor": 2}), ("contrast", {"factor": 0.5})
    # 0.4,0.8 -> 0.8,1.0 (clipped) -> 0.85,0.95   versus   0.5,0.7 -> 1.0,1.0
    np.testing.assert_allclose(Shift([brighten, flatten])(image), [[0.85, 0.95]], atol=1e-6)
    np.testing.assert_allclose(Shift([flatten, brighten])(image), [[1.0, 1.0]], atol=1e-6)


@pytest.mark.parametrize("name", ["gaussian_noise", "poisson_noise", "occlusion"])
def test_seed_and_index_decide_the_output(name):
    image = textured()
    first = Shift([(name, 3)], seed=42)
    again = Shift([(name, 3)], seed=42)
    np.testing.assert_array_equal(first(image, index=4), again(image, index=4))
    np.testing.assert_array_equal(first(image), first(image, index=0))
    assert not np.array_equal(first(image, index=4), first(image, index=5))
    assert not np.array_equal(first(image), Shift([(name, 3)], seed=43)(image))


def test_step_position_changes_the_noise():
    grey = np.full((32, 32), 0.5)
    alone = Shift([NOISE], seed=1)(grey) - 0.5
    second = Shift([("brightness", {"factor": 1.0}), NOISE], seed=1)(grey) - 0.5
    assert abs(np.corrcoef(alone.ravel(), second.ravel())[0, 1]) < 0.2


def test_global_numpy_state_is_neither_used_nor_changed():
    np.random.seed(0)  # noqa: NPY002
    before = np.random.get_state()[1].copy()  # noqa: NPY002
    Shift([NOISE], seed=1)(textured())
    np.testing.assert_array_equal(before, np.random.get_state()[1])  # noqa: NPY002


def test_no_seed_gives_fresh_noise_on_every_call():
    shift = Shift([NOISE])
    image = textured()
    assert not np.array_equal(shift(image), shift(image))


def test_apply_many_uses_position_as_index():
    image = textured()
    shift = Shift([NOISE], seed=9)
    results = list(shift.apply_many([image, image, image]))
    for index, result in enumerate(results):
        np.testing.assert_array_equal(result, shift(image, index=index))
    assert not np.array_equal(results[0], results[1])


def test_apply_many_is_lazy():
    images = (textured(seed=i) for i in count())  # infinite
    results = Shift([NOISE], seed=0).apply_many(images)
    assert next(results).shape == (64, 48)
    assert next(results).shape == (64, 48)


def test_apply_many_rejects_a_single_path():
    with pytest.raises(ValueError, match="iterable of images"):
        Shift([NOISE]).apply_many("scan.png")


def test_shift_can_be_pickled():
    shift = Shift([NOISE, ("clahe", {"clip_limit": 2, "tile_grid": [4, 4]})], seed=3)
    image = textured()
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(shift))(image), shift(image))


def test_unknown_step_lists_valid_names():
    with pytest.raises(ValueError, match="'blurr'.*clahe.*gaussian_blur.*poisson_noise"):
        Shift([("blurr", 3)])


def test_unknown_parameter_lists_valid_names():
    with pytest.raises(ValueError, match="'radius'.*sigma.*kernel_size"):
        Shift([("gaussian_blur", {"sigma": 1, "radius": 3})])


def test_missing_parameter_is_named():
    with pytest.raises(ValueError, match="quality"):
        Shift([("jpeg", {})])


@pytest.mark.parametrize("severity", [0, 6, -1, 2.5, True, "3", None])
def test_severity_must_be_1_to_5(severity):
    with pytest.raises(ValueError, match="1 to 5"):
        Shift([("jpeg", severity)])


def test_clahe_has_no_severity():
    with pytest.raises(ValueError, match="clip_limit.*tile_grid"):
        Shift([("clahe", 3)])


@pytest.mark.parametrize("step", ["jpeg", ("jpeg",), ("jpeg", 1, 2), 5, ([], 1)])
def test_malformed_steps_raise(step):
    with pytest.raises(ValueError, match="step"):
        Shift([step])


@pytest.mark.parametrize(
    ("name", "parameters"),
    [
        ("gaussian_noise", {"std": -0.1}),
        ("gaussian_noise", {"std": float("nan")}),
        ("gaussian_noise", {"std": "high"}),
        ("poisson_noise", {"peak": 0}),
        ("gaussian_blur", {"sigma": 0}),
        ("gaussian_blur", {"sigma": 1, "kernel_size": 4}),
        ("motion_blur", {"kernel_size": 4}),
        ("motion_blur", {"kernel_size": 5.5}),
        ("motion_blur", {"kernel_size": 5, "angle": float("inf")}),
        ("contrast", {"factor": -1}),
        ("brightness", {"factor": -1}),
        ("jpeg", {"quality": 0}),
        ("jpeg", {"quality": 101}),
        ("occlusion", {"fraction": 0}),
        ("occlusion", {"fraction": 1.1}),
        ("clahe", {"clip_limit": 0, "tile_grid": (8, 8)}),
        ("clahe", {"clip_limit": 1, "tile_grid": 8}),
        ("clahe", {"clip_limit": 1, "tile_grid": (8, 0)}),
    ],
)
def test_impossible_parameter_values_raise_when_built(name, parameters):
    with pytest.raises(ValueError, match=name):
        Shift([(name, parameters)])


@pytest.mark.parametrize("seed", [-1, 1.5, "a"])
def test_bad_seeds_raise(seed):
    with pytest.raises(ValueError, match="seed"):
        Shift([NOISE], seed=seed)


def test_negative_index_raises():
    with pytest.raises(ValueError, match="index"):
        Shift([NOISE], seed=1)(textured(), index=-1)
