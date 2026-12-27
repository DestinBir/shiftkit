"""Generated test images."""

import numpy as np

DTYPES = (np.uint8, np.uint16, np.float32, np.float64)
SCALE = {np.uint8: 255, np.uint16: 65535, np.float32: 1.0, np.float64: 1.0}


def textured(shape=(64, 48), dtype=np.uint8, seed=0):
    """Smooth gradients plus stripes and speckle, spanning roughly 0.1 to 0.9."""
    height, width = shape[:2]
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width]
    base = 0.5 + 0.2 * np.sin(x / 5) * np.cos(y / 7) + 0.1 * (y / height - 0.5)
    if len(shape) == 3:
        base = base[..., None]
    image = np.clip(base + rng.uniform(-0.15, 0.15, shape), 0, 1)
    if np.issubdtype(dtype, np.integer):
        return np.rint(image * SCALE[dtype]).astype(dtype)
    return image.astype(dtype)


def unit(image):
    """Rescale to float64 on 0-1, by dtype."""
    return image.astype(np.float64) / SCALE[image.dtype.type]
