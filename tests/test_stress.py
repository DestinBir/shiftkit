"""Scoring a predictor under every degradation."""

import json

import cv2
import numpy as np
import pytest
from helpers import textured

from shiftkit import Shift, stress_test

NAMES = [
    "gaussian_noise", "poisson_noise", "gaussian_blur", "motion_blur",
    "contrast", "brightness", "jpeg", "occlusion",
]  # fmt: skip


def bright(images):
    """Predict 1 for images brighter than mid-grey."""
    return [int(image.mean() > 127) for image in images]


def flat(level):
    return np.full((16, 16), level, np.uint8)


# Truth is "brighter than mid-grey". Scaling by 0.9, 0.8, 0.7, 0.55, 0.4 darkens
# 150 -> 135, 120, ... and 240 -> 216, 192, 168, 132, 96.
IMAGES = [flat(20), flat(60), flat(150), flat(240)]
LABELS = [0, 0, 1, 1]


def test_scores_and_drops_for_a_known_predictor():
    result = stress_test(bright, IMAGES, LABELS, degradations=["brightness"])
    assert result.clean_score == 1.0
    assert result.scores == {"brightness": {1: 1.0, 2: 0.75, 3: 0.75, 4: 0.75, 5: 0.5}}
    assert result.drops == {"brightness": {1: 0.0, 2: 0.25, 3: 0.25, 4: 0.25, 5: 0.5}}


def test_defaults_cover_every_degradation_and_severity_without_clahe():
    result = stress_test(bright, IMAGES, LABELS, seed=0)
    assert list(result.scores) == NAMES
    assert all(list(by_severity) == [1, 2, 3, 4, 5] for by_severity in result.scores.values())


def test_unmodified_images_come_first_then_each_shift():
    seen = []

    def record(images):
        seen.extend(images)
        return [0] * len(images)

    images = [textured(seed=i) for i in range(3)]
    stress_test(
        record,
        images,
        [0, 0, 0],
        degradations=["jpeg", "gaussian_noise"],
        severities=[2, 4],
        seed=5,
        batch_size=2,
    )
    expected = list(images)
    for name in ("jpeg", "gaussian_noise"):
        for severity in (2, 4):
            expected += Shift([(name, severity)], seed=5).apply_many(images)
    assert len(seen) == len(expected) == 15
    for got, want in zip(seen, expected, strict=True):
        np.testing.assert_array_equal(got, want)


def test_batches():
    sizes = []

    def record(images):
        assert isinstance(images, list)
        sizes.append(len(images))
        return [0] * len(images)

    stress_test(record, [flat(0)] * 5, [0] * 5, degradations=[], batch_size=2)
    assert sizes == [2, 2, 1]
    sizes.clear()
    stress_test(record, [flat(0)] * 33, [0] * 33, degradations=[])
    assert sizes == [32, 1]


def test_seed_makes_results_reproducible():
    def noisy_guess(images):
        return [int(image[0, 0]) % 2 for image in images]

    images = [textured(seed=i) for i in range(20)]
    runs = [stress_test(noisy_guess, images, [0, 1] * 10, seed=3) for _ in range(2)]
    assert runs[0] == runs[1]


def test_accepts_paths_and_generators(tmp_path):
    paths = []
    for i, image in enumerate(IMAGES):
        paths.append(str(tmp_path / f"{i}.png"))
        cv2.imwrite(paths[-1], image)
    result = stress_test(bright, (p for p in paths), iter(LABELS), degradations=["brightness"])
    assert result.clean_score == 1.0
    assert result.scores["brightness"][5] == 0.5


def test_a_predictor_that_edits_its_input_does_no_harm():
    def destructive(images):
        predictions = bright(images)
        for image in images:
            image[:] = 0
        return predictions

    images = [image.copy() for image in IMAGES]
    result = stress_test(destructive, images, LABELS, degradations=["brightness"], severities=[1])
    assert result.scores["brightness"][1] == 1.0
    np.testing.assert_array_equal(images[3], IMAGES[3])


def test_string_labels_and_numpy_predictions():
    def predict(images):
        return np.array(["tb" if image.mean() > 127 else "normal" for image in images])

    labels = ["normal", "normal", "tb", "normal"]
    assert stress_test(predict, IMAGES, labels, degradations=[]).clean_score == 0.75


def test_custom_metric_receives_labels_then_predictions():
    def recall(labels, predictions):
        return np.float32(predictions[labels == 1].mean())

    result = stress_test(bright, IMAGES, [1, 1, 1, 1], degradations=[], metric=recall)
    assert result.clean_score == 0.5
    result = stress_test(lambda x: [1] * len(x), IMAGES, LABELS, degradations=[], metric=recall)
    assert result.clean_score == 1.0


@pytest.mark.parametrize("labels", [[0, 0, 1], [0, 0, 1, 1, 1], []])
def test_label_count_must_match(labels):
    with pytest.raises(ValueError, match="4 images"):
        stress_test(bright, IMAGES, labels)


@pytest.mark.parametrize("predictions", [[0], [0] * 5, 1, np.zeros((4, 1)), np.zeros((4, 2))])
def test_predictions_must_be_one_per_image(predictions):
    with pytest.raises(ValueError, match="one label per image"):
        stress_test(lambda images: predictions, IMAGES, LABELS)


def test_labels_must_be_one_dimensional():
    with pytest.raises(ValueError, match="labels"):
        stress_test(bright, IMAGES, np.eye(4))


@pytest.mark.parametrize("name", ["blurr", "clahe"])
def test_unknown_degradations_list_valid_names(name):
    with pytest.raises(ValueError, match=f"'{name}'.*gaussian_noise.*occlusion"):
        stress_test(bright, IMAGES, LABELS, degradations=[name])


@pytest.mark.parametrize(
    "options", [{"severities": [0]}, {"severities": [6]}, {"batch_size": 0}, {"seed": -1}]
)
def test_bad_options_raise_before_predicting(options):
    def never(images):
        raise AssertionError("predict was called")

    with pytest.raises(ValueError):
        stress_test(never, IMAGES, LABELS, **options)


def test_no_images_raises():
    with pytest.raises(ValueError, match="at least one image"):
        stress_test(bright, [], [])


def test_print_and_to_dict():
    result = stress_test(bright, IMAGES, LABELS, degradations=["brightness", "jpeg"])
    text = str(result)
    for part in ("clean", "1.000", "brightness", "jpeg", "0.750", "0.250"):
        assert part in text
    data = result.to_dict()
    assert data["clean_score"] == 1.0
    assert data["scores"]["brightness"][2] == 0.75
    assert data["drops"]["brightness"][2] == 0.25
    assert type(data["scores"]["brightness"][2]) is float
    json.dumps(data)
