"""Scoring a predictor under every degradation and severity."""

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass
from itertools import islice
from typing import Any

import numpy as np

from shiftkit._images import ImageSource, as_images, load
from shiftkit._shift import Shift
from shiftkit._steps import DEGRADATIONS, SEVERITIES, check_severity

Scores = dict[str, dict[int, float]]


@dataclass(frozen=True)
class StressReport:
    """Result of `stress_test`. Print it for a table.

    Attributes:
        clean_score: Score on the unmodified images.
        scores: Score by degradation name, then severity.
        drops: `clean_score` minus each score, so a positive drop means a lower score.
        image_count: Number of images.
    """

    clean_score: float
    scores: Scores
    drops: Scores
    image_count: int

    def to_dict(self) -> dict[str, Any]:
        """Return the report as nested dictionaries of plain Python types."""
        return asdict(self)

    def __str__(self) -> str:
        lines = [f"{self.image_count} images, clean score {self.clean_score:.3f}"]
        for title, table in (("score", self.scores), ("drop from clean", self.drops)):
            if table:
                severities = next(iter(table.values()))
                header = "".join(f"{severity:>8}" for severity in severities)
                lines += ["", f"{title + ' by severity':<28}{header}"]
            for name, by_severity in table.items():
                cells = "".join(f"{value:>8.3f}" for value in by_severity.values())
                lines.append(f"{name:<28}{cells}")
        return "\n".join(lines)


def stress_test(
    predict: Callable[[list[np.ndarray]], Sequence[Any]],
    images: Iterable[ImageSource],
    labels: Iterable[Any],
    *,
    degradations: Iterable[str] | None = None,
    severities: Iterable[int] | None = None,
    batch_size: int = 32,
    seed: int | None = None,
    metric: Callable[[np.ndarray, np.ndarray], float] | None = None,
) -> StressReport:
    """Score a predictor on the original images, then under each degradation and severity.

    Args:
        predict: Takes a list of image arrays, each with the shape and dtype of its source,
            and returns one class label per image.
        images: Arrays or file paths. Files are read batch by batch, not all at once.
        labels: The true label of each image.
        degradations: Names to test. By default all of them; `clahe` is an enhancement and
            is not available here.
        severities: Integers from 1 to 5. By default all five.
        batch_size: Most images given to `predict` at once.
        seed: Makes the degradations reproducible, as for `Shift`.
        metric: Called as `metric(labels, predictions)` with two NumPy arrays; returns a
            number. By default accuracy. Drops assume that higher is better.

    Returns:
        A `StressReport` with the clean score, every degraded score and every drop.

    Raises:
        ValueError: If the numbers of images, labels and predictions disagree, or an option
            is invalid.
    """
    names = list(DEGRADATIONS) if degradations is None else list(dict.fromkeys(degradations))
    levels = list(SEVERITIES) if severities is None else list(severities)
    for name in names:
        if name not in DEGRADATIONS:
            raise ValueError(
                f"unknown degradation {name!r}; valid degradations: {', '.join(DEGRADATIONS)}"
            )
    for level in levels:
        check_severity(level)
    levels = [int(level) for level in dict.fromkeys(levels)]
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, not {batch_size}")
    shifts = {name: {level: Shift([(name, level)], seed) for level in levels} for name in names}

    sources = list(as_images(images))
    truth = np.asarray(list(labels))
    if not sources:
        raise ValueError("stress_test needs at least one image")
    if len(truth) != len(sources):
        raise ValueError(f"got {len(sources)} images but {len(truth)} labels")
    if truth.ndim != 1:
        raise ValueError(f"labels must be one label per image, got shape {truth.shape}")
    metric = metric or _accuracy

    def score(inputs: Iterator[np.ndarray]) -> float:
        predictions = []
        while batch := list(islice(inputs, batch_size)):
            predictions.append(_predict(predict, batch))
        return float(metric(truth, np.concatenate(predictions)))

    # Copies, so that a predictor which edits its input cannot alter the caller's images.
    clean = score(load(source).copy() for source in sources)
    scores = {
        name: {level: score(shift.apply_many(sources)) for level, shift in by_level.items()}
        for name, by_level in shifts.items()
    }
    drops = {
        name: {level: clean - value for level, value in by_level.items()}
        for name, by_level in scores.items()
    }
    return StressReport(clean, scores, drops, len(sources))


def _predict(
    predict: Callable[[list[np.ndarray]], Sequence[Any]], batch: list[np.ndarray]
) -> np.ndarray:
    size = len(batch)
    predictions = np.asarray(predict(batch))
    if predictions.shape != (size,):
        raise ValueError(
            f"predict must return one label per image: expected {size} labels, "
            f"got an array of shape {predictions.shape}"
        )
    return predictions


def _accuracy(labels: np.ndarray, predictions: np.ndarray) -> float:
    return np.mean(labels == predictions)
