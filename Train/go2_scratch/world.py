"""Static scenes on the GPU: ray casting with warp, footprint tests on floor maps. No physics engine."""

from multiprocessing import get_context
from typing import Dict, List

import numpy as np
import torch
import warp as wp

import scenes
from scenes import CELL, COARSE, NX, NY, STEP, X0, Y0

SPACING = 40.0  # metres between scene origins in the shared mesh
wp.config.quiet = True
wp.init()


@wp.kernel
def _cast(mesh: wp.uint64, origin: wp.array(dtype=wp.vec3), direction: wp.array(dtype=wp.vec3), per: int, reach: float, out: wp.array(dtype=wp.float32)):
    k = wp.tid()
    q = wp.mesh_query_ray(mesh, origin[k // per], direction[k], reach)
    out[k] = wp.where(q.result, q.t, wp.inf)


def make_scenes(seed: int, count: int, workers: int = 40) -> List[Dict]:
    chunk = 32
    jobs = [(seed * 100003 + k, chunk) for k in range(-(-count // chunk))]
    with get_context("spawn").Pool(workers) as pool:
        rows = [r for part in pool.imap_unordered(scenes.build, jobs, 1) for r in part]
    return rows[:count]


class World:
    """A pool of scenes. Positions are scene-local; index `s` selects the scene."""

    def __init__(self, rows: List[Dict], device: str = "cuda:0"):
        self.device, self.n = device, len(rows)
        side = int(np.ceil(np.sqrt(self.n)))
        shift = np.stack([(np.arange(self.n) % side - side / 2) * SPACING, (np.arange(self.n) // side - side / 2) * SPACING, np.zeros(self.n)], 1).astype(np.float32)
        points = np.concatenate([r["tri"] + shift[k] for k, r in enumerate(rows)])
        self.mesh = wp.Mesh(points=wp.array(points, dtype=wp.vec3, device=device), indices=wp.array(np.arange(len(points), dtype=np.int32), device=device))
        T = lambda k, t: torch.as_tensor(np.stack([r[k] for r in rows]), dtype=t, device=device)
        self.shift = torch.as_tensor(shift, device=device)
        self.z, self.top, self.flags = T("z", torch.half), T("top", torch.half), T("flags", torch.uint8)
        self.pairs, self.movers, self.route = T("pairs", torch.float32), T("movers", torch.float32), T("route", torch.half)
        self.room = torch.tensor([r["room"] for r in rows], dtype=torch.float32, device=device)
        self.kind = torch.tensor([r["kind"] for r in rows], device=device)

    def index(self, x: torch.Tensor, y: torch.Tensor):
        i, j = ((x - X0) / CELL).floor().long(), ((y - Y0) / CELL).floor().long()
        inside = (i >= 0) & (i < NX) & (j >= 0) & (j < NY)
        return i.clamp(0, NX - 1), j.clamp(0, NY - 1), inside

    def height(self, s: torch.Tensor, p: torch.Tensor, what: str = "z") -> torch.Tensor:
        """Map value at points p (n, k, 2) of scenes s (n,). Outside the map the floor is flat."""
        i, j, inside = self.index(p[..., 0], p[..., 1])
        return torch.where(inside, getattr(self, what)[s[:, None], i, j].float(), 0.0)

    def way(self, s: torch.Tensor, k: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """Walking distance (n,) from points p (n, 2) to the goal of pair k, bilinear."""
        r = self.route
        x, y = (p[:, 0] - X0) / (CELL * COARSE) - 0.5, (p[:, 1] - Y0) / (CELL * COARSE) - 0.5
        x, y = x.clamp(0, r.shape[2] - 1.001), y.clamp(0, r.shape[3] - 1.001)
        i, j = x.long(), y.long()
        a, b = x - i, y - j
        at = lambda i, j: r[s, k, i, j].float()
        return (1 - a) * ((1 - b) * at(i, j) + b * at(i, j + 1)) + a * ((1 - b) * at(i + 1, j) + b * at(i + 1, j + 1))

    def hits(self, s: torch.Tensor, p: torch.Tensor, ground: torch.Tensor) -> torch.Tensor:
        """Which footprint points (n, k, 2) touch something for a robot standing at height `ground` (n,)."""
        i, j, inside = self.index(p[..., 0], p[..., 1])
        s = s[:, None]
        f, z = self.flags[s, i, j], self.z[s, i, j].float()
        touch = ((f & 1) > 0) | (((f & 2) > 0) & (z > ground[:, None] + STEP))
        return (touch & inside) | (p.abs().amax(-1) > self.room[s])

    def cast(self, s: torch.Tensor, origin: torch.Tensor, rays: torch.Tensor, reach: float) -> torch.Tensor:
        """Ray parameter (n, k) for origins (n, 3) and directions (n, k, 3); inf when nothing is hit."""
        n, k = rays.shape[:2]
        length = rays.norm(dim=-1, keepdim=True)
        o = (origin + self.shift[s]).contiguous()
        d = (rays / length).reshape(-1, 3).contiguous()
        out = torch.empty(n * k, device=self.device)
        wp.launch(_cast, n * k, [self.mesh.id, wp.from_torch(o, wp.vec3), wp.from_torch(d, wp.vec3), k, reach, wp.from_torch(out)], device=self.device)
        wp.synchronize_device(self.device)
        return out.view(n, k) / length[..., 0]


def cast_boxes(t: torch.Tensor, origin: torch.Tensor, rays: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """Add moving boxes (n, m, 3) to ray parameters t (n, k)."""
    inv = torch.where(rays.abs() < 1e-8, 1e-8, rays).reciprocal()
    for m in range(lo.shape[1]):
        a, b = (lo[:, m, None] - origin[:, None]) * inv, (hi[:, m, None] - origin[:, None]) * inv
        near, far = torch.minimum(a, b).amax(-1), torch.maximum(a, b).amin(-1)
        t = torch.where((near > 0) & (near < far), torch.minimum(t, near), t)
    return t
