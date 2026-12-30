# Image restoration

MATH235 SVD image compression and restoration experiment

## Run the experiment

From the project directory, install the dependencies once.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Run the script with an image path.

```sh
.venv/bin/python svd_image.py "photo.jpg"
```

The script opens a comparison window and writes the figure, reference PNG,
five reconstructed PNGs and five SVD archives to `results/photo/`.
Running again with the same name replaces matching output files.
Use `--output` to keep experiments separate, or `--no-show` to skip the window.

To try five specific ranks and a different maximum side length, run

```sh
.venv/bin/python svd_image.py "photo.jpg" --size 512 --ranks 2 5 10 20 50 --output results/custom
```

## How to read the results

The reference fits inside 256 × 256 pixels by default. The script preserves
aspect ratio, leaves smaller images at their original size and puts transparent
pixels over white. Both dimensions must be at least five pixels after resizing.

**Color and rank.** Each red, green and blue channel is an independent matrix.
For each channel, the script factors the matrix once and keeps the largest
`k` singular values with the corresponding singular vectors.

$$
A_k = \sum_{i=1}^{k} \sigma_i u_i v_i^T
$$

For a 256 × 256 reference the defaults are 2, 4, 8, 15 and 30. The defaults
adapt to the dimensions so the largest rank usually fits just inside the raw
RGB storage budget. Custom ranks can go up to the smaller image dimension.

**Error.** The relative Frobenius error measures the combined change across
all three channels after rounding and clipping to displayable pixel values.
The reference is the resized image, so resizing contributes no error to this
measurement.

$$
\text{Relative error} =
\frac{\sqrt{\sum_{i,j,c}(A_{ijc} - \hat A_{ijc})^2}}
     {\sqrt{\sum_{i,j,c}A_{ijc}^2}}
$$

A perfect reconstruction has 0% error, including the all-black special case.
The heatmaps show where the changes occur. Brighter pixels mean larger
absolute differences averaged over the three channels. All five maps use
the same scale, with differences of 64 or more shown at maximum brightness.

**Storage.** For height `h` and width `w`, the raw RGB image needs `3hw`
bytes. The SVD uses 32-bit floats, so the factors need
`3 × 4 × k × (h + w + 1)` bytes plus archive headers. The script measures the
actual file sizes. Each row of the terminal table compares one rank.

| Column | Meaning |
| --- | --- |
| Rel. err. | Relative Frobenius error as a percentage |
| NPZ bytes | Size of the saved SVD factors, including headers |
| Saved/raw | Percentage saved by the NPZ compared with raw RGB pixels |
| Saved/PNG | Percentage saved by the NPZ compared with the reference PNG |
| PNG bytes | Size of the reconstructed image encoded as a PNG |

Negative savings mean the SVD file is larger. The original input file size
is printed for context because its resolution or encoding may differ.

## Reconstruct from saved factors

This example restores a preview from a rank-2 archive without the original image.

```python
import numpy as np
from PIL import Image
from svd_image import reconstruct_image

with np.load("results/photo/rank_2.npz") as factors:
    rgb = reconstruct_image(**factors)
Image.fromarray(rgb).show()
```
