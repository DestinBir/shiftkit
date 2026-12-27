# shiftkit

A model trained on clean images often meets worse ones in use: noisier, blurrier, darker or
heavily compressed. This change is called domain shift. shiftkit helps you study it in three
ways:

- `Shift` degrades images in a controlled, reproducible way.
- `compare` measures how two groups of images differ. It needs no labels.
- `stress_test` scores your model under each type of degradation, at five severities.

It works on any grayscale or RGB image and with any machine learning framework. The first
presets are for chest X-rays and come from a study of tuberculosis screening.

## Installation

shiftkit needs Python 3.11 or later. From a copy of this repository:

```sh
pip install .
```

It installs NumPy and `opencv-python-headless`.

> **Warning:** `opencv-python-headless` conflicts with `opencv-python`. Both packages install
> the same `cv2` module and overwrite each other's files. If your environment already has
> `opencv-python`, install shiftkit in a separate one, or uninstall `opencv-python` first.

## Usage

The examples generate small random images so that you can run them as they are. With real
data, pass your own arrays or file paths.

### Degrade an image: `Shift`

List the steps in order. Give each one a severity from 1 (mild) to 5 (strong), or its exact
parameters.

```python
import numpy as np
from shiftkit import Shift

image = np.random.default_rng(0).integers(0, 256, (224, 224), dtype=np.uint8)

shift = Shift([("gaussian_blur", 3), ("jpeg", {"quality": 40})], seed=7)
degraded = shift(image)

print(degraded.shape, degraded.dtype)  # (224, 224) uint8
```

The output has the shape and dtype of the input, and the input is never modified. With a
`seed`, the same image always gives the same result. Without one, each call is different.

### Use a preset: `Shift.preset`

```python
import numpy as np
from shiftkit import Shift

image = np.random.default_rng(0).integers(0, 256, (224, 224), dtype=np.uint8)

shift = Shift.preset("xray-heavy", seed=42)
degraded = shift(image)
```

| Preset | Steps |
|---|---|
| `xray-clean` | CLAHE only: a light contrast enhancement |
| `xray-moderate` | slight blur, lower contrast, slightly darker, light noise |
| `xray-heavy` | strong blur, very low contrast, JPEG, darker, Gaussian and Poisson noise |

The exact values are in `src/shiftkit/presets.toml`.

### Degrade a set of images: `apply_many`

Each image gets its own noise, decided by the seed and its position in the set. Results are
computed one at a time, so the set does not have to fit in memory.

```python
import numpy as np
from shiftkit import Shift

rng = np.random.default_rng(0)
images = [rng.integers(0, 256, (224, 224), dtype=np.uint8) for _ in range(3)]

shift = Shift.preset("xray-moderate", seed=42)
for degraded in shift.apply_many(images):
    print(degraded.mean())
```

To get the same result for one image on its own, pass its position: `shift(images[2], index=2)`.

### Measure the shift between two groups: `compare`

```python
import numpy as np
from shiftkit import Shift, compare

rng = np.random.default_rng(0)
clean_images = [rng.integers(50, 200, (224, 224), dtype=np.uint8) for _ in range(5)]
field_images = list(Shift.preset("xray-heavy", seed=1).apply_many(clean_images))

report = compare(clean_images, field_images)
print(report)
print(report.brightness.effect_size)
data = report.to_dict()  # plain Python types
```

Each group needs at least two images. For every image, on a 0-1 grayscale, `compare` computes:

| Statistic | Definition |
|---|---|
| brightness | mean |
| contrast | standard deviation |
| noise | noise standard deviation, by Immerkaer's estimator |
| sharpness | variance of the Laplacian |

The report gives both group means, their difference (target minus reference) and the effect
size: Cohen's d, the difference divided by the pooled standard deviation. If neither group
varies at all, the effect size is 0 when the means are equal and infinite when they differ.

Two cautions when you read the results:

- **Noise raises measured sharpness.** A blurred but noisy image can score as sharp, so read
  the two together.
- **Noise and sharpness depend on resolution.** `compare` warns when the median image sizes
  of the groups differ.

### Test a model: `stress_test`

Wrap your model in a function that takes a list of image arrays and returns one class label
per image. Do your own resizing and normalisation inside it.

```python
import numpy as np
from shiftkit import stress_test

rng = np.random.default_rng(0)
labels = [0, 1] * 10
images = [rng.integers(0, 120 + 100 * label, (64, 64), dtype=np.uint8) for label in labels]


def predict(batch):
    return [int(image.mean() > 85) for image in batch]


results = stress_test(predict, images, labels, seed=42)
print(results)
print(results.clean_score, results.drops["brightness"][5])
```

The unmodified images are scored first, then every degradation at every severity: 41 passes
over your images by default. To run fewer, use `degradations=["jpeg", "contrast"]` or
`severities=[1, 3, 5]`. `batch_size` sets how many images `predict` receives at once.

The score is accuracy unless you pass `metric`, a function called as
`metric(labels, predictions)`. The drop is the clean score minus the degraded score, so it
assumes that higher is better.

## Degradations

| Name | Parameter | Severity 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| `gaussian_noise` | `std` | 0.01 | 0.02 | 0.04 | 0.08 | 0.15 |
| `poisson_noise` | `peak`: photon count at white | 255 | 120 | 60 | 30 | 15 |
| `gaussian_blur` | `sigma`, optional `kernel_size` | 0.5 | 1.0 | 1.5 | 2.5 | 4.0 |
| `motion_blur` | `kernel_size`, `angle` (default 45) | 5 | 9 | 15 | 21 | 31 |
| `contrast` | `factor`, around the image mean | 0.8 | 0.65 | 0.5 | 0.35 | 0.2 |
| `brightness` | `factor` | 0.9 | 0.8 | 0.7 | 0.55 | 0.4 |
| `jpeg` | `quality` | 75 | 50 | 30 | 15 | 7 |
| `occlusion` | `fraction` of the area, as one black rectangle | 0.02 | 0.05 | 0.10 | 0.15 | 0.25 |

**These severity values are starting points chosen by judgement.** They were not measured on
real field images, and severity 3 of one degradation is not equivalent to severity 3 of
another. If you know the conditions you want to imitate, set the parameters yourself.

`std` is on the 0-1 scale. Blur sizes are in pixels, so the same severity affects a small
image more than a large one.

The `motion_blur` angle is measured anticlockwise from the image's main diagonal (top left to
bottom right), as in the original study code. The default of 45 therefore blurs horizontally.

One more step, `clahe`, takes `clip_limit` and `tile_grid`, for example
`("clahe", {"clip_limit": 1.5, "tile_grid": (8, 8)})`. It enhances local contrast instead of
degrading the image, so it has no severity and `stress_test` leaves it out.

## Supported images

- Arrays shaped (H, W), (H, W, 1) or (H, W, 3), or paths of image files. Colour is RGB, not
  OpenCV's BGR.
- `uint8` (0-255), `uint16` (0-65535), and `float32` or `float64` (0-1). The range comes from
  the dtype and is never guessed from the pixel values.
- Anything else raises a `ValueError`, including float values outside 0-1, NaN and files with
  an alpha channel.
- Files are used as stored. EXIF rotation is not applied.

A 12-bit scan stored as `uint16` uses only 1/16 of the range and will look almost black.
Rescale it to the full range first.

## Limitations

- **Simulated shift does not prove performance on real field images.** Real equipment
  produces effects that these steps do not reproduce. A model that passes `stress_test` can
  still fail in the field, so test it on real images too.
- **shiftkit is not a clinical validation tool.** Do not use its results as evidence that a
  model is safe or effective for patients.
- The X-ray presets follow the code of one study. The study's paper prints different values;
  the preset file records the difference.
- `compare` describes four simple properties. Two groups can match on all four and still
  differ in ways that matter to a model.
- `jpeg` and `clahe` work in 8-bit, so they reduce the precision of `uint16` and float images.
- Version 0.1.0 only simulates and measures shift. It does not correct images, adapt models or
  read DICOM files.

## Development

```sh
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
.venv/bin/ruff check
```

## Licence

MIT. See `LICENSE`.
