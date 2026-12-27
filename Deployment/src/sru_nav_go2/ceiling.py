"""Show Landing v3/v4 the flat ceiling they were trained under.

Pipes, lamps and depth holes in a real ceiling make these policies stop in
open space. Zeroing the ceiling restores motion but costs avoidance in
simulation, so it is replaced by a plane instead.
"""

from typing import Sequence

import cv2
import numpy as np

CEILING_ABOVE_CAMERA = 2.5  # metres, height of the plane shown to the policy
REPLACE_ABOVE_CAMERA = 1.8  # metres, anything higher counts as ceiling
TRAINING_RANGE = 8.0        # metres, farthest depth seen in training

# Training camera (640x480), see nav_sim_isaac/rendering/camera_lens.py
FX, FY, CX, CY = 295.4847, 295.6570, 313.9964, 242.4080
ROWS, COLS = 40, 64


def _pixel_rays() -> np.ndarray:
    """Return unit-depth rays (forward, left, up) of the 40x64 network image."""
    v, u = np.mgrid[:ROWS, :COLS]
    left = -(u * 10 + 4.5 - CX) / FX
    up = -(v * 12 + 5.5 - CY) / FY
    return np.stack([np.ones_like(up), left, up], axis=-1).astype(np.float32)


RAYS = _pixel_rays()


def flatten_ceiling(depth: np.ndarray, gravity: Sequence[float]) -> np.ndarray:
    """Return the 40x64 network input with a flat ceiling.

    Args:
        depth: Metric depth, 0 where invalid. 4:3 or taller (Odin 1600x1296).
        gravity: Unit gravity direction in the body frame.
    """
    height, width = depth.shape
    crop = max(height - width * 3 // 4, 0) // 2  # Odin rows outside the training view
    image = cv2.resize(depth[crop:height - crop], (COLS, ROWS),
                       interpolation=cv2.INTER_LINEAR)
    rise = -(RAYS @ np.asarray(gravity, dtype=np.float32))
    plane = CEILING_ABOVE_CAMERA / np.maximum(rise, 1e-6)
    plane[plane > TRAINING_RANGE] = 0.0
    replace = (image * rise > REPLACE_ABOVE_CAMERA) | ((image == 0) & (plane > 0))
    return np.where(replace, plane, image).astype(np.float32)
