"""Shrink an Odin1 depth image to the 40x64 network input. Shared by training and deployment.

Resizing by picking single pixels loses most of the valid neighbours: on real recordings 15 % of the
network image was empty although only 0.6 % of the areas had no reading at all. Each output cell takes the
20th percentile of the valid readings in its area, so thin and near obstacles survive and holes are filled.
"""

import numpy as np

ROWS, COLS = 40, 64
NEAR, FAR = 0.25, 10.0  # metres, readings outside count as missing
QUANTILE = 0.2
DENSE = 12  # readings per side of an area that are enough; full Odin images are thinned to this density
MIN_VALID = 0.01  # share of valid readings below which the cell stays empty


def pool(depth: np.ndarray) -> np.ndarray:
    """Return the (40, 64) float32 image of a metric depth image, 0 where nothing was measured."""
    stride = max(1, min(depth.shape[0] // ROWS, depth.shape[1] // COLS) // DENSE)
    depth = depth[stride // 2 :: stride, stride // 2 :: stride]
    h, w = depth.shape[0] // ROWS, depth.shape[1] // COLS
    top, left = (depth.shape[0] - h * ROWS) // 2, (depth.shape[1] - w * COLS) // 2
    cells = depth[top : top + h * ROWS, left : left + w * COLS]
    cells = cells.reshape(ROWS, h, COLS, w).transpose(0, 2, 1, 3).reshape(ROWS, COLS, h * w)
    valid = np.isfinite(cells) & (cells >= NEAR) & (cells <= FAR)
    count = valid.sum(-1)
    ordered = np.sort(np.where(valid, cells, np.inf), axis=-1)
    pick = np.take_along_axis(ordered, (count * QUANTILE).astype(int)[..., None].clip(max=h * w - 1), -1)[..., 0]
    return np.where(count >= max(1, MIN_VALID * h * w), pick, 0.0).astype(np.float32)
