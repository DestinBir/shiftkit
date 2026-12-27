"""Seeded pipelines of image degradations."""

import tomllib
from collections.abc import Iterable, Iterator
from importlib.resources import files
from numbers import Integral
from typing import Any, Self

import numpy as np

from shiftkit._images import ImageSource, as_images, from_unit, load, to_unit
from shiftkit._steps import build_step


class Shift:
    """A reproducible pipeline of image degradations.

    Args:
        steps: Pairs applied in order. Each is `(name, severity)`, with an integer severity
            from 1 (mild) to 5 (strong), or `(name, {parameters})`.
        seed: A non-negative integer that makes every output reproducible. With `None`,
            each call draws fresh randomness.

    Raises:
        ValueError: If a step, parameter or severity is unknown or out of range.

    Example:
        >>> shift = Shift([("gaussian_blur", 3), ("jpeg", {"quality": 40})], seed=7)
        >>> degraded = shift(image)
    """

    def __init__(
        self, steps: Iterable[tuple[str, int | dict[str, Any]]], seed: int | None = None
    ) -> None:
        if seed is not None:
            _check_count("seed", seed)
        self.seed = seed
        self._steps = [build_step(step) for step in steps]

    @classmethod
    def preset(cls, name: str, seed: int | None = None) -> Self:
        """Build one of the pipelines shipped with the package.

        Args:
            name: `"xray-clean"`, `"xray-moderate"` or `"xray-heavy"`.
            seed: As for `Shift`.

        Raises:
            ValueError: If there is no preset called `name`.
        """
        presets = tomllib.loads(
            files("shiftkit").joinpath("presets.toml").read_text(encoding="utf-8")
        )
        if name not in presets:
            valid = ", ".join(sorted(presets))
            raise ValueError(f"unknown preset {name!r}; valid presets: {valid}")
        return cls(presets[name]["steps"], seed=seed)

    def __call__(self, image: ImageSource, index: int = 0) -> np.ndarray:
        """Return a degraded copy of one image.

        Args:
            image: An array shaped (H, W), (H, W, 1) or (H, W, 3), or the path of an image
                file. Colour arrays are RGB. Integer images span their dtype's full range
                and float images span 0-1.
            index: The image's position in its set. With a seed, the same image and index
                always give the same output, and different indexes give different noise.

        Returns:
            A new array with the shape and dtype of the input. For a path, the shape and
            dtype are those stored in the file.

        Raises:
            ValueError: If the image cannot be read or is not in a supported format.
        """
        _check_count("index", index)
        source = load(image)
        unit = to_unit(source)
        for position, step in enumerate(self._steps):
            result = step(unit, self._generator(index, position))
            unit = np.clip(result, 0, 1).astype(np.float32, copy=False)
        return from_unit(unit, like=source)

    def apply_many(self, images: Iterable[ImageSource]) -> Iterator[np.ndarray]:
        """Lazily degrade a set of images, using each one's position as its index.

        Args:
            images: Any iterable of arrays or file paths, including a generator.

        Returns:
            An iterator that computes each result when it is asked for.
        """
        return (self(image, index) for index, image in enumerate(as_images(images)))

    def _generator(self, index: int, position: int) -> np.random.Generator:
        if self.seed is None:
            return np.random.default_rng()
        sequence = np.random.SeedSequence(int(self.seed), spawn_key=(int(index), position))
        return np.random.default_rng(sequence)

    def __repr__(self) -> str:
        return f"Shift({self._steps}, seed={self.seed})"


def _check_count(name: str, value: object) -> None:
    if not isinstance(value, Integral) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, not {value!r}")
