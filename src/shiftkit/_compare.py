"""Label-free measurement of the shift between two groups of images."""

import math
import warnings
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np

from shiftkit._images import ImageSource, as_images, load, to_unit

_IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)
# Differences and spreads below this are rounding error on the 0-1 scale.
_NEGLIGIBLE = 1e-12


@dataclass(frozen=True)
class StatisticComparison:
    """One image statistic compared between the two groups.

    Attributes:
        reference_mean: Mean of the statistic over the reference images.
        target_mean: Mean of the statistic over the target images.
        difference: `target_mean - reference_mean`.
        effect_size: Cohen's d, the difference divided by the pooled sample standard
            deviation. If neither group varies, it is 0.0 when the means are equal and
            positive or negative infinity when they differ.
    """

    reference_mean: float
    target_mean: float
    difference: float
    effect_size: float


@dataclass(frozen=True)
class ComparisonReport:
    """Result of `compare`. Print it for a table.

    Attributes:
        brightness: Mean grey level.
        contrast: Standard deviation of the grey levels.
        noise: Noise standard deviation, by Immerkaer's estimator.
        sharpness: Variance of the Laplacian. Noise raises it as well as detail does.
        reference_count: Number of reference images.
        target_count: Number of target images.
        reference_size: Median (height, width) of the reference images.
        target_size: Median (height, width) of the target images.
    """

    brightness: StatisticComparison
    contrast: StatisticComparison
    noise: StatisticComparison
    sharpness: StatisticComparison
    reference_count: int
    target_count: int
    reference_size: tuple[float, float]
    target_size: tuple[float, float]

    def to_dict(self) -> dict[str, Any]:
        """Return the report as nested dictionaries of plain Python types."""
        data = asdict(self)
        data["reference_size"] = list(self.reference_size)
        data["target_size"] = list(self.target_size)
        return data

    def __str__(self) -> str:
        lines = [
            f"Reference: {self.reference_count} images, median size {_size(self.reference_size)}",
            f"Target:    {self.target_count} images, median size {_size(self.target_size)}",
            "",
            f"{'statistic':<12}{'reference':>12}{'target':>12}"
            f"{'difference':>12}{'effect size':>13}",
        ]
        for name in ("brightness", "contrast", "noise", "sharpness"):
            row: StatisticComparison = getattr(self, name)
            lines.append(
                f"{name:<12}{row.reference_mean:>12.4g}{row.target_mean:>12.4g}"
                f"{row.difference:>+12.3g}{row.effect_size:>+13.2f}"
            )
        return "\n".join(lines)


def compare(reference: Iterable[ImageSource], target: Iterable[ImageSource]) -> ComparisonReport:
    """Measure how two groups of images differ, without labels.

    Four statistics are computed per image on 0-1 grayscale: brightness, contrast, noise and
    sharpness. Noise and sharpness depend on resolution, so compare images of similar size.
    Noise also raises measured sharpness: a noisy, blurred image can score as sharp.

    Args:
        reference: At least two images, as arrays or file paths, such as the training set.
        target: At least two images to compare with them, such as field images.

    Returns:
        A `ComparisonReport` with group means, differences and effect sizes.

    Raises:
        ValueError: If a group has fewer than two images, or an image is invalid or smaller
            than 3x3 pixels.

    Warns:
        UserWarning: If the median image sizes of the two groups differ.
    """
    reference_values, reference_size = _measure(reference, "reference")
    target_values, target_size = _measure(target, "target")
    if reference_size != target_size:
        warnings.warn(
            f"median image sizes differ (reference {_size(reference_size)}, target "
            f"{_size(target_size)}); noise and sharpness depend on resolution, so their "
            "differences may not reflect image quality",
            UserWarning,
            stacklevel=2,
        )
    rows = [
        _compare_statistic(before, after)
        for before, after in zip(reference_values.T, target_values.T, strict=True)
    ]
    return ComparisonReport(
        *rows,
        reference_count=len(reference_values),
        target_count=len(target_values),
        reference_size=reference_size,
        target_size=target_size,
    )


def _measure(images: Iterable[ImageSource], side: str) -> tuple[np.ndarray, tuple[float, float]]:
    """Return one row of statistics per image, and the median (height, width)."""
    rows, sizes = [], []
    for source in as_images(images):
        unit = to_unit(load(source))
        if min(unit.shape[:2]) < 3:
            raise ValueError(f"compare needs images of at least 3x3 pixels, got {unit.shape}")
        rows.append(_statistics(unit))
        sizes.append(unit.shape[:2])
    if len(rows) < 2:
        raise ValueError(f"{side} needs at least two images, got {len(rows)}")
    height, width = np.median(sizes, axis=0)
    return np.array(rows), (float(height), float(width))


def _statistics(unit: np.ndarray) -> tuple[float, float, float, float]:
    grey = unit if unit.ndim == 2 else cv2.cvtColor(unit, cv2.COLOR_RGB2GRAY)
    grey = grey.astype(np.float64)
    # Immerkaer (1996), "Fast Noise Variance Estimation": mean absolute response to a filter
    # that ignores constant and linear structure. Border pixels lack neighbours, so skip them.
    response = cv2.filter2D(grey, cv2.CV_64F, _IMMERKAER)[1:-1, 1:-1]
    noise = math.sqrt(math.pi / 2) / 6 * np.abs(response).mean()
    sharpness = cv2.Laplacian(grey, cv2.CV_64F).var()
    return grey.mean(), grey.std(), noise, sharpness


def _compare_statistic(reference: np.ndarray, target: np.ndarray) -> StatisticComparison:
    difference = float(target.mean() - reference.mean())
    squares = sum(((group - group.mean()) ** 2).sum() for group in (reference, target))
    spread = math.sqrt(squares / (len(reference) + len(target) - 2))
    if spread > _NEGLIGIBLE:
        effect = difference / spread
    elif abs(difference) <= _NEGLIGIBLE:
        effect = 0.0
    else:
        effect = math.copysign(math.inf, difference)
    return StatisticComparison(
        float(reference.mean()), float(target.mean()), difference, float(effect)
    )


def _size(size: tuple[float, float]) -> str:
    return f"{size[0]:g}x{size[1]:g}"
