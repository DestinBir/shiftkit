"""The steps a `Shift` can apply.

Each step is a frozen dataclass whose fields are its parameters. Calling it takes a float32
image on 0-1, shaped (H, W) or (H, W, 3), plus a random generator, and returns a new image.
`Shift` clips the result to 0-1.
"""

import math
from collections.abc import Callable
from dataclasses import MISSING, dataclass, fields
from numbers import Integral, Real
from typing import Any

import cv2
import numpy as np

Step = Callable[[np.ndarray, np.random.Generator], np.ndarray]


@dataclass(frozen=True)
class GaussianNoise:
    """Add normal noise with standard deviation `std`."""

    std: float

    def __post_init__(self) -> None:
        _require(_is_number(self.std) and self.std >= 0, "std must be a number >= 0")

    def __call__(self, image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return image + self.std * rng.standard_normal(image.shape, dtype=np.float32)


@dataclass(frozen=True)
class PoissonNoise:
    """Replace each pixel by a photon count, where white expects `peak` photons."""

    peak: float

    def __post_init__(self) -> None:
        _require(_is_number(self.peak) and self.peak > 0, "peak must be a number > 0")

    def __call__(self, image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return rng.poisson(image * self.peak) / self.peak


@dataclass(frozen=True)
class GaussianBlur:
    """Blur with a Gaussian; without `kernel_size`, OpenCV sizes the kernel from `sigma`."""

    sigma: float
    kernel_size: int | None = None

    def __post_init__(self) -> None:
        _require(_is_number(self.sigma) and self.sigma > 0, "sigma must be a number > 0")
        _require(
            self.kernel_size is None or _is_odd(self.kernel_size),
            "kernel_size must be a positive odd integer",
        )

    def __call__(self, image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        size = self.kernel_size or 0
        return cv2.GaussianBlur(image, (size, size), self.sigma)


@dataclass(frozen=True)
class MotionBlur:
    """Smear along a line of `kernel_size` pixels.

    As in the original study code, `angle` turns the line anticlockwise from the image's main
    diagonal (top left to bottom right), so the default of 45 smears horizontally.
    """

    kernel_size: int
    angle: float = 45.0

    def __post_init__(self) -> None:
        _require(_is_odd(self.kernel_size), "kernel_size must be a positive odd integer")
        _require(_is_number(self.angle), "angle must be a finite number")

    def __call__(self, image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        size, centre = self.kernel_size, self.kernel_size // 2
        rotation = cv2.getRotationMatrix2D((centre, centre), self.angle, 1.0)
        kernel = cv2.warpAffine(np.eye(size), rotation, (size, size))
        return cv2.filter2D(image, -1, kernel / kernel.sum())


@dataclass(frozen=True)
class Contrast:
    """Scale the distance of every pixel from the image mean by `factor`."""

    factor: float

    def __post_init__(self) -> None:
        _require(_is_number(self.factor) and self.factor >= 0, "factor must be a number >= 0")

    def __call__(self, image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        mean = image.mean()
        return mean + self.factor * (image - mean)


@dataclass(frozen=True)
class Brightness:
    """Multiply every pixel by `factor`."""

    factor: float

    def __post_init__(self) -> None:
        _require(_is_number(self.factor) and self.factor >= 0, "factor must be a number >= 0")

    def __call__(self, image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return image * self.factor


@dataclass(frozen=True)
class Jpeg:
    """Encode as an 8-bit JPEG of the given `quality` and decode again."""

    quality: int

    def __post_init__(self) -> None:
        _require(
            _is_integer(self.quality) and 1 <= self.quality <= 100,
            "quality must be an integer from 1 to 100",
        )

    def __call__(self, image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if max(image.shape[:2]) > 65500:
            raise ValueError(f"jpeg supports at most 65500 pixels per side, got {image.shape}")
        colour = image.ndim == 3
        pixels = _to_8bit(image)
        if colour:
            pixels = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
        _, data = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, int(self.quality)])
        pixels = cv2.imdecode(data, cv2.IMREAD_COLOR if colour else cv2.IMREAD_GRAYSCALE)
        if colour:
            pixels = cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)
        return _from_8bit(pixels)


@dataclass(frozen=True)
class Occlusion:
    """Black out one rectangle covering `fraction` of the area, at a random place."""

    fraction: float

    def __post_init__(self) -> None:
        _require(
            _is_number(self.fraction) and 0 < self.fraction <= 1,
            "fraction must be a number above 0 and at most 1",
        )

    def __call__(self, image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        height, width = image.shape[:2]
        # Aspect ratio relative to the image, from 1:2 to 2:1, limited to what fits.
        stretch = 2.0 ** rng.uniform(-1, 1)
        share = min(max(math.sqrt(self.fraction * stretch), self.fraction), 1.0)
        box_height = max(1, round(share * height))
        box_width = min(width, max(1, round(self.fraction * height * width / box_height)))
        top = rng.integers(height - box_height + 1)
        left = rng.integers(width - box_width + 1)
        result = image.copy()
        result[top : top + box_height, left : left + box_width] = 0
        return result


@dataclass(frozen=True)
class Clahe:
    """Equalise local contrast in 8-bit, on the lightness channel of colour images."""

    clip_limit: float
    tile_grid: tuple[int, int]

    def __post_init__(self) -> None:
        _require(
            _is_number(self.clip_limit) and self.clip_limit > 0, "clip_limit must be a number > 0"
        )
        _require(
            isinstance(self.tile_grid, (tuple, list))
            and len(self.tile_grid) == 2
            and all(_is_integer(tiles) and tiles > 0 for tiles in self.tile_grid),
            "tile_grid must be two positive integers",
        )

    def __call__(self, image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        clahe = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=tuple(self.tile_grid))
        pixels = _to_8bit(image)
        if image.ndim == 2:
            return _from_8bit(clahe.apply(pixels))
        lab = cv2.cvtColor(pixels, cv2.COLOR_RGB2LAB)
        lab[..., 0] = clahe.apply(lab[..., 0].copy())
        return _from_8bit(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))


# Name -> (class, parameter set by severity, its values for severity 1 to 5).
# The values are starting points chosen by judgement, not measured from field images.
DEGRADATIONS: dict[str, tuple[type, str, tuple[float, ...]]] = {
    "gaussian_noise": (GaussianNoise, "std", (0.01, 0.02, 0.04, 0.08, 0.15)),
    "poisson_noise": (PoissonNoise, "peak", (255, 120, 60, 30, 15)),
    "gaussian_blur": (GaussianBlur, "sigma", (0.5, 1.0, 1.5, 2.5, 4.0)),
    "motion_blur": (MotionBlur, "kernel_size", (5, 9, 15, 21, 31)),
    "contrast": (Contrast, "factor", (0.8, 0.65, 0.5, 0.35, 0.2)),
    "brightness": (Brightness, "factor", (0.9, 0.8, 0.7, 0.55, 0.4)),
    "jpeg": (Jpeg, "quality", (75, 50, 30, 15, 7)),
    "occlusion": (Occlusion, "fraction", (0.02, 0.05, 0.10, 0.15, 0.25)),
}
# Steps without a severity scale: enhancements, which `stress_test` leaves out.
ENHANCEMENTS: dict[str, type] = {"clahe": Clahe}
SEVERITIES = (1, 2, 3, 4, 5)


def build_step(spec: Any) -> Step:  # noqa: ANN401  validates arbitrary user input
    """Turn `(name, severity)` or `(name, {parameters})` into a step."""
    if not isinstance(spec, (tuple, list)) or len(spec) != 2 or not isinstance(spec[0], str):
        raise ValueError(f"a step must be (name, severity) or (name, {{parameters}}), not {spec!r}")
    name, setting = spec
    if name in DEGRADATIONS:
        kind, scaled, levels = DEGRADATIONS[name]
    elif name in ENHANCEMENTS:
        kind, scaled, levels = ENHANCEMENTS[name], None, ()
    else:
        valid = ", ".join(sorted([*DEGRADATIONS, *ENHANCEMENTS]))
        raise ValueError(f"unknown step {name!r}; valid steps: {valid}")

    parameters = {field.name: field.default for field in fields(kind)}
    if not isinstance(setting, dict):
        if scaled is None:
            raise ValueError(
                f"{name} has no severity; give its parameters: {', '.join(parameters)}"
            )
        check_severity(setting)
        setting = {scaled: levels[setting - 1]}
    unknown = [key for key in setting if key not in parameters]
    if unknown:
        raise ValueError(
            f"unknown parameter {unknown[0]!r} for {name}; valid parameters: "
            f"{', '.join(parameters)}"
        )
    missing = [
        key for key, default in parameters.items() if default is MISSING and key not in setting
    ]
    if missing:
        raise ValueError(f"{name} needs a value for: {', '.join(missing)}")
    try:
        return kind(**setting)
    except ValueError as error:
        raise ValueError(f"{name}: {error}") from None


def check_severity(severity: Any) -> None:  # noqa: ANN401  validates arbitrary user input
    """Raise unless `severity` is an integer from 1 to 5."""
    if not _is_integer(severity) or severity not in SEVERITIES:
        raise ValueError(f"severity must be an integer from 1 to 5, not {severity!r}")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _is_number(value: object) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _is_integer(value: object) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool)


def _is_odd(value: object) -> bool:
    return _is_integer(value) and value > 0 and value % 2 == 1


def _to_8bit(image: np.ndarray) -> np.ndarray:
    return np.rint(image * 255).astype(np.uint8)


def _from_8bit(image: np.ndarray) -> np.ndarray:
    return image.astype(np.float32) / 255
