"""Batched depth ray casting and 5 Hz command integration, for learning and rapid screening."""

import numpy as np
import torch
from nav_sim import go2_frames
from nav_sim_isaac.rendering.camera_lens import (
    REAL_RGBD_CX,
    REAL_RGBD_CY,
    REAL_RGBD_FX,
    REAL_RGBD_FY,
)

from landscape import parts

D = "cuda"


def T(x):
    return torch.as_tensor(np.asarray(x), device=D, dtype=torch.float32)


def rot(x, theta):
    c, s = theta.cos(), theta.sin()
    return torch.stack((c * x[:, 0] - s * x[:, 1], s * x[:, 0] + c * x[:, 1]), 1)


def command(raw):
    a, b, c = raw.tanh().unbind(1)
    return torch.stack(
        (torch.where(a > 0, (a * 1.1).clamp_max(1.0), a) * 0.60, 0.27 * b, 0.765 * c), 1
    )


def obs(v, last, pos, yaw, goal):
    xy = rot(goal - pos, -yaw)
    dist = xy.norm(dim=1, keepdim=True) + 1e-6
    zero = torch.zeros_like(dist)
    return torch.cat(
        (
            v[:, :2],
            zero,
            zero,
            zero,
            v[:, 2:],
            zero,
            zero,
            zero - 1,
            last,
            xy / dist,
            zero,
            dist.log1p(),
        ),
        1,
    )


def rect(x0, y0, x1, y1, height=1.6):
    return [[x0, y0, 0.0], [x1, y1, height]]


class Scene:
    def __init__(self, cases, steps=60):
        self.cases = list(cases)
        self.n = len(self.cases)
        self.group = T([c["group"] for c in self.cases]).long()
        self.ang = T([c["angle"] for c in self.cases])
        self.d = T([c["dist"] for c in self.cases])
        self.goal = self.d[:, None] * torch.stack(
            (self.ang.deg2rad().cos(), self.ang.deg2rad().sin()), 1
        )
        self.room = T([c["room"] for c in self.cases])
        self.boxes = []
        for i in range(max(len(c["boxes"]) for c in self.cases)):
            self.boxes.append(
                T(
                    [
                        c["boxes"][i]
                        if len(c["boxes"]) > i
                        else rect(95.0, 95.0, 96.0, 96.0)
                        for c in self.cases
                    ]
                )
            )
        y, x = np.mgrid[:40, :64]
        self.rays = T(
            np.stack(
                [
                    np.ones_like(y),
                    (95.32 - 3 * x - 1) / 88.48,
                    (61.69 - 3 * y - 1) / 68.27,
                ],
                -1,
            ).reshape(-1, 3)
        )
        self.offset = T([0.258, 0, 0.154])
        self.depth_clip = (0.25, 10.0)
        self.lo = torch.stack([-self.room, -self.room, torch.zeros_like(self.room)], 1)
        self.hi = torch.stack(
            [self.room, self.room, torch.full_like(self.room, 3.0)], 1
        )
        self.drop = None
        if any(c.get("drop", 0) > 0 for c in self.cases):
            inds = [i for i, c in enumerate(self.cases) if c.get("drop", 0) > 0]
            self.drop_ids = torch.tensor(inds, device=D)
            noise = []
            for i in inds:
                c = self.cases[i]
                r = np.random.default_rng(c["seed"])
                mask = r.random((steps, 40, 64)) < c["drop"]
                if c.get("sign") == -1:
                    mask = mask[:, :, ::-1]
                noise.append(mask.reshape(steps, -1))
            self.drop = torch.as_tensor(np.stack(noise, 1), device=D)

    def pose(self, p, theta):
        c, s = theta.cos(), theta.sin()
        o = torch.zeros_like(c)
        R = torch.stack((c, -s, o, s, c, o, o, o, o + 1), 1).view(-1, 3, 3)
        xyz = torch.cat([p, o[:, None] + 0.305], 1)
        return xyz, R

    def depth(self, xyz, R, i):
        origin = (xyz + (R * self.offset).sum(-1))[:, None, :]
        dirs = self.rays @ R.transpose(1, 2)
        inv = torch.where(dirs.abs() < 1e-8, 1e-8, dirs).reciprocal()
        distance = (
            torch.where(dirs > 0, self.hi[:, None], self.lo[:, None]) - origin
        ) * inv
        t = distance.amin(-1)
        for b in self.boxes:
            l = (b[:, 0, None] - origin) * inv
            h = (b[:, 1, None] - origin) * inv
            near = torch.minimum(l, h).amax(-1)
            far = torch.maximum(l, h).amin(-1)
            t = torch.where((near > 0) & (near < far), torch.minimum(t, near), t)
        t = torch.where((t < self.depth_clip[0]) | (t > self.depth_clip[1]), 0.0, t)
        if self.drop is not None:
            t[self.drop_ids] = t[self.drop_ids].masked_fill(self.drop[i], 0.0)
        return t.reshape(-1, 1, 40, 64)


def start(n):
    h = c = torch.zeros(n, 512, device=D)
    last = cmd = v = torch.zeros(n, 3, device=D)
    yaw = torch.zeros(n, device=D)
    pos = torch.zeros(n, 2, device=D)
    return pos, yaw, v, last, cmd, h, c


def clearance(sc, p, R):
    pts = (
        p[:, None, :2]
        + R[:, None, :2, 0] * T([-0.23, -0.115, 0, 0.115, 0.23])[None, :, None]
    )
    d = sc.room - pts.abs().amax((1, 2))
    for b in sc.boxes:
        d = torch.minimum(
            d,
            (pts - pts.clamp(b[:, 0, None, :2], b[:, 1, None, :2])).norm(dim=2).amin(1),
        )
    return d - 0.19


class OdinScene(Scene):
    def __init__(self, cases, steps=61, profile="real"):
        super().__init__(cases, steps)
        self.profile = profile
        ext = go2_frames.T_TRUNK_CAMERA
        self.offset = T(ext[:3, 3])
        self.optical = T(ext[:3, 2])
        y, x = np.mgrid[:40, :64]
        # Equivalent output pixel center of the 640x480 -> 64x40 resize
        xx = (x * 10 + 4.5 - REAL_RGBD_CX) / REAL_RGBD_FX
        yy = (y * 12 + 5.5 - REAL_RGBD_CY) / REAL_RGBD_FY
        self.rays = T(
            np.stack([xx, yy, np.ones_like(xx)], -1).reshape(-1, 3) @ ext[:3, :3].T
        )
        self.depth_clip = (0.0 if profile == "sim" else 0.25, 8.0)


class Surfaces:
    def __init__(self, cases, steps, profile):
        super().__init__(cases, steps, profile)
        # Ceiling is independent of requested height. Avoid synthetic height cues.
        self.hi[:, 2] = T([c.get("ceiling", 3.0) for c in cases])
        self.items = []
        geom = [list(parts(c["terrain"])) if c.get("terrain") else [] for c in cases]
        # First element may be pitched. All other steps and landings are axis aligned.
        for j in range(max(map(len, geom))):
            subset = [i for i, q in enumerate(geom) if len(q) > j]
            centers, dims, angles = zip(*(geom[i][j] for i in subset))
            C = np.cos(angles)
            S = np.sin(angles)
            mats = [[[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]] for c, s in zip(C, S)]
            ids = (
                torch.tensor(subset, device=self.hi.device, dtype=torch.long)
                if len(subset) < len(cases)
                else None
            )
            self.items.append(
                (
                    ids,
                    T(centers)[:, None],
                    T(dims)[:, None] * 0.5,
                    T(mats) if any(angles) else None,
                )
            )

    @staticmethod
    def intersect(t, origin, inv, lo, hi):
        l = (lo - origin) * inv
        h = (hi - origin) * inv
        near = torch.minimum(l, h).amax(-1)
        far = torch.maximum(l, h).amin(-1)
        return torch.where((near > 0) & (near < far), torch.minimum(t, near), t)

    @staticmethod
    def inv(dirs):
        return torch.where(
            dirs.abs() < 1.0e-8, torch.where(dirs > 0, 1.0e-8, -1.0e-8), dirs
        ).reciprocal()

    def raycast(self, origin, dirs):
        inv = self.inv(dirs)
        t = (
            (torch.where(dirs > 0, self.hi[:, None], self.lo[:, None]) - origin) * inv
        ).amin(-1)
        for b in self.boxes:
            t = self.intersect(t, origin, inv, b[:, 0, None], b[:, 1, None])
        for ids, center, ext, r in self.items:
            if ids is not None:
                tt, o, iv = t[ids], origin[ids], inv[ids]
            else:
                tt, o, iv = t, origin, inv
            o = o - center
            if r is not None:
                o = o @ r
                iv = self.inv((dirs if ids is None else dirs[ids]) @ r)
            values = self.intersect(tt, o, iv, -ext, ext)
            if ids is None:
                t = values
            else:
                t[ids] = values
        return t

    def depth(self, xyz, R, i):
        origin = (xyz + (R * self.offset).sum(-1))[:, None, :]
        dirs = self.rays @ R.transpose(1, 2)
        t = self.raycast(origin, dirs)
        if hasattr(self, "grid"):
            img = self.grid.post(t)
        else:
            img = torch.where(
                (t < self.depth_clip[0]) | (t > self.depth_clip[1]), 0.0, t
            ).reshape(-1, 40, 64)
        if self.drop is not None:
            img[self.drop_ids] = img[self.drop_ids].masked_fill(
                self.drop[i].reshape(-1, 40, 64), 0.0
            )
        return img[:, None]


class HillScene(Surfaces, OdinScene):
    pass


def scene(cases):
    sc = OdinScene(cases, steps=94)
    sc.guide = T([c["guide"] for c in cases])
    sc.turn = T([c["kind"] == "turn" for c in cases]).bool()
    return sc
