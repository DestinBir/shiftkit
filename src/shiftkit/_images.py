"""Image input: loading, validation and conversion to and from the 0-1 working range."""

from collections.abc import Iterable
from os import PathLike
from pathlib import Path

import cv2
import numpy as np

ImageSource = np.ndarray | str | PathLike[str]
"""An image array (RGB if in colour) or the path of an image file."""

# White level of each supported dtype. The range is never guessed from pixel values.
_WHITE = {np.uint8: 255, np.uint16: 65535, np.float32: 1, np.float64: 1}


def load(source: ImageSource) -> np.ndarray:
    """Return a validated image array, reading it first if `source` is a path."""
    if isinstance(source, (str, PathLike)):
        image, origin = _read(Path(source)), f"{source}: "
    elif isinstance(source, np.ndarray):
        image, origin = source, ""
    else:
        raise ValueError(
            f"an image must be a NumPy array or a file path, not {type(source).__name__}"
        )
    _validate(image, origin)
    return image


def as_images(images: Iterable[ImageSource]) -> Iterable[ImageSource]:
    """Reject a lone path, which Python would otherwise iterate letter by letter."""
    if isinstance(images, (str, PathLike)):
        raise ValueError(f"expected an iterable of images, not the single path {str(images)!r}")
    return images


def to_unit(image: np.ndarray) -> np.ndarray:
    """Copy a validated image to float32 on 0-1, as (H, W) or (H, W, 3)."""
    unit = image.astype(np.float32, order="C")
    unit /= _WHITE[image.dtype.type]
    return unit[..., 0] if unit.ndim == 3 and unit.shape[2] == 1 else unit


def from_unit(unit: np.ndarray, like: np.ndarray) -> np.ndarray:
    """Convert a 0-1 image back to the shape and dtype of `like`."""
    if np.issubdtype(like.dtype, np.integer):
        unit = np.rint(unit * _WHITE[like.dtype.type])
    return unit.astype(like.dtype).reshape(like.shape)


def _read(path: Path) -> np.ndarray:
    try:
        data = np.frombuffer(path.read_bytes(), np.uint8)
        # IMREAD_UNCHANGED keeps the stored dtype.
        image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if data.size else None
    except (OSError, cv2.error) as error:
        raise ValueError(f"cannot read image file {path}: {error}") from error
    if image is None:
        raise ValueError(f"cannot read image file {path}: not a supported image")
    if image.ndim == 3 and image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def _validate(image: np.ndarray, origin: str) -> None:
    if image.ndim not in (2, 3) or image.shape[2:] not in ((), (1,), (3,)) or image.size == 0:
        raise ValueError(
            f"{origin}unsupported image shape {image.shape}; "
            "expected (H, W), (H, W, 1) or (H, W, 3)"
        )
    if image.dtype.type not in _WHITE:
        raise ValueError(
            f"{origin}unsupported image dtype {image.dtype}; "
            "expected uint8, uint16, float32 or float64"
        )
    if np.issubdtype(image.dtype, np.floating):
        low, high = float(image.min()), float(image.max())  # NaN propagates through both
        if np.isnan(low):
            raise ValueError(f"{origin}image contains NaN")
        if low < 0 or high > 1:
            raise ValueError(f"{origin}float images must lie within 0-1, got {low:g} to {high:g}")
