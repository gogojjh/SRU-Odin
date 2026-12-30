"""Odin1 depth as the network sees it: sub-rays pooled like depth_pool, lidar noise and holes."""

import numpy as np
import torch

from depth_pool import COLS, FAR, NEAR, QUANTILE, ROWS

FX, FY, CX, CY, WIDTH, HEIGHT = 738.71, 739.14, 785.74, 654.77, 1600, 1296  # calibrated 2026-09-30
SUB = 2  # sub-rays per side of a cell
# Camera in the trunk frame, columns right, down, forward (nav_sim.go2_frames.T_TRUNK_CAMERA).
MOUNT_R = [[-0.0102, -0.00217, 0.99995], [-0.99995, 0.00008, -0.0102], [-0.00006, -1.0, -0.00217]]
MOUNT_P = [0.1582, 0.0905, 0.323]


def rays(device: str) -> torch.Tensor:
    """(cells * SUB**2, 3) directions in the trunk frame with unit image depth, sub-rays of a cell adjacent."""
    h, w = HEIGHT // ROWS, WIDTH // COLS
    top, left = (HEIGHT - h * ROWS) // 2, (WIDTH - w * COLS) // 2
    v, u, a, b = np.meshgrid(np.arange(ROWS), np.arange(COLS), np.arange(SUB), np.arange(SUB), indexing="ij")
    y, x = top + h * (v + (a + 0.5) / SUB) - 0.5, left + w * (u + (b + 0.5) / SUB) - 0.5
    d = np.stack([(x - CX) / FX, (y - CY) / FY, np.ones_like(x)], -1).reshape(-1, 3)
    return torch.tensor(d @ np.array(MOUNT_R).T, dtype=torch.float32, device=device)


def pool(t: torch.Tensor) -> torch.Tensor:
    """Same rule as depth_pool.pool for (n, cells * SUB**2) sub-rays."""
    t = t.view(len(t), ROWS, COLS, SUB * SUB)
    t = torch.where((t >= NEAR) & (t <= FAR), t, torch.inf)
    count = t.isfinite().sum(-1)
    pick = t.sort(-1).values.gather(-1, (count * QUANTILE).long().clamp(max=SUB * SUB - 1)[..., None])[..., 0]
    return torch.where(count > 0, pick, 0.0)


class Noise:
    """Per-episode strength of the disturbances; new random fields for every image."""

    def __init__(self, n: int, device: str):
        self.level = torch.zeros(n, 5, device=device)  # range noise, wrong side at edges, scattered holes, block holes, blackouts
        self.dark = torch.zeros(n, device=device)
        self.resample(torch.arange(n, device=device))

    def resample(self, ids: torch.Tensor) -> None:
        u = torch.rand(len(ids), 8, device=self.level.device)
        self.level[ids, 0] = 0.5 + u[:, 0]
        self.level[ids, 1] = 0.05 * u[:, 1]
        self.level[ids, 2] = torch.where(u[:, 4] < 0.7, 0.25 * u[:, 2] ** 2, 0.0)
        self.level[ids, 4] = torch.where(u[:, 6] < 0.15, 0.02 + 0.06 * u[:, 7], 0.0)
        self.dark[ids] = 0
        self.level[ids, 3] = torch.where(u[:, 5] < 0.5, 0.25 * u[:, 3] ** 2, 0.0)

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        n, d = len(img), img.device
        lv = self.level[:, :, None, None]
        out = img + torch.randn_like(img) * (0.005 + 0.001 * img) * lv[:, 0]
        # Mixed readings at depth edges: take a neighbour's value.
        roll = torch.roll(img, (int(torch.randint(-1, 2, ())), int(torch.randint(-1, 2, ()))), (1, 2))
        edge = (roll - img).abs() > 0.3
        out = torch.where(edge & (torch.rand_like(img) < 6 * lv[:, 1]) & (roll > 0), roll, out)
        # Holes: single cells, more of them far away, and connected blocks.
        lost = torch.rand_like(img) < lv[:, 2] * (0.3 + img / 5.0).clamp(max=1.5)
        blob = torch.nn.functional.interpolate(torch.rand(n, 1, 11, 17, device=d), (ROWS, COLS), mode="bilinear", align_corners=False)[:, 0]
        lost |= blob < torch.where(lv[:, 3] > 0, 0.12 + 0.55 * lv[:, 3], -1.0)
        # The whole image is gone for up to one second.
        start = (self.dark <= 0) & (torch.rand(n, device=d) < self.level[:, 4])
        self.dark = torch.where(start, torch.randint(1, 6, (n,), device=d).float(), self.dark - 1)
        lost |= (self.dark > 0)[:, None, None]
        return torch.where((img > 0) & ~lost & (out >= NEAR) & (out <= FAR), out, 0.0)
