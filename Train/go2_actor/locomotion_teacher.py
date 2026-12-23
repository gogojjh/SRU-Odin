"""Training-only teacher. Time-to-go over (x, y, yaw) with privileged geometry.

The frozen locomotion policy executes the returned velocities in Isaac Sim, so a
layout is only called passable when the legged robot completed it without contact.
Nothing here is exported or available to the student.
"""

import hashlib
import itertools
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SPINE = (-0.23, -0.115, 0.0, 0.115, 0.23)
RADIUS = 0.19
SCALE = (0.66, 0.27, 0.765)
HARD = 0.05  # required clearance of a planned route, m
BIG = 90.0
# Candidate body velocities vx, vy, wz.
AXES = ([-0.24, -0.16, 0, 0.16, 0.24, 0.32, 0.42, 0.54], [-0.24, -0.16, 0, 0.16, 0.24], [-0.6, -0.3, 0, 0.3, 0.6])
GRID = dict(xs=(-3.6, 226), ys=(-4.6, 185))  # covers goals beside and behind the start


def to_raw(v: torch.Tensor) -> torch.Tensor:
    """Invert the fixed Go2 command calibration."""
    fwd = torch.where(v[..., :1] > 0, v[..., :1] / SCALE[0], v[..., :1] / 0.60)
    rest = v[..., 1:] / v.new_tensor(SCALE[1:])
    return torch.cat([fwd, rest], -1).clamp(-0.95, 0.95).atanh()


class Teacher:
    def __init__(self, cases: List[Dict], cell: float = 0.05, headings: int = 16, xs: Tuple = (-1.7, 188), ys: Tuple = (-2.0, 81)):
        self.dev, self.cell, self.nh, self.n = "cuda", cell, headings, len(cases)
        T = lambda x: torch.as_tensor(np.asarray(x), device=self.dev).float()
        (self.x0, nx), (self.y0, ny) = xs, ys
        self.gx = self.x0 + cell * torch.arange(nx, device=self.dev)
        self.gy = self.y0 + cell * torch.arange(ny, device=self.dev)
        self.gh = 2 * math.pi / headings * torch.arange(headings, device=self.dev)
        m = max(len(c["boxes"]) for c in cases)
        far = [[95.0, 95.0, 0.0], [96.0, 96.0, 1.0]]
        self.box = T([c["boxes"] + [far] * (m - len(c["boxes"])) for c in cases])
        ter = [c.get("terrain") for c in cases]
        self.start = T([t["start"] if t else 50.0 for t in ter])
        self.top = T([t["top"] if t else 60.0 for t in ter])
        self.half = T([t["width"] / 2 if t else 9.0 for t in ter])
        self.goal = T([c["targets"][0] for c in cases])
        self.mob = None  # moving boxes at the current step, see disturb.Walkers.state
        # The solve takes minutes on large grids and scene files are reused often.
        keep = [[c["boxes"], c["targets"], c.get("terrain")] for c in cases]
        key = hashlib.sha256(json.dumps([keep, cell, headings, xs, ys, 2]).encode()).hexdigest()[:20]
        store = Path(os.environ["GO2_PLAN_CACHE"]) / f"{key}.pt" if os.getenv("GO2_PLAN_CACHE") else None
        if store and store.exists():
            self.V, self.open, self.rest = torch.load(store, map_location=self.dev, weights_only=True)
        else:
            # Generated scenes were already checked for a route, so one solve is enough.
            known = torch.tensor([c.get("family") in ("blocks", "rooms", "walkers") for c in cases])
            order = torch.cat([torch.where(known)[0], torch.where(~known)[0]])
            parts = [self._solve(i, k) for k in (True, False) for i in torch.where(known == k)[0].split(24) if len(i)]
            back = order.argsort().to(self.dev)
            self.V, self.open, self.rest = (torch.cat([p[k] for p in parts])[back] for k in range(3))
            if store:
                torch.save((self.V.cpu(), self.open.cpu(), self.rest.cpu()), store)
        self.cands = T(
            list(
                itertools.product(*AXES)
            )
        )

    def clearance(self, i, x, y, h) -> torch.Tensor:
        """Capsule to obstacle or platform edge distance. Broadcast over trailing dims."""
        lead = (slice(None),) + (None,) * (x.dim() - 1)
        out = torch.full_like(x, 9.0)
        for s in SPINE:
            px, py = x + s * h.cos(), y + s * h.sin()
            for k in range(self.box.shape[1]):
                b = self.box[i, k]
                dx = px - px.clamp(b[:, 0, 0][lead], b[:, 1, 0][lead])
                dy = py - py.clamp(b[:, 0, 1][lead], b[:, 1, 1][lead])
                out = torch.minimum(out, torch.hypot(dx, dy) - RADIUS)
        # The evaluation counts the trunk centre outside half width - 0.20 as leaving.
        edge = self.half[i][lead] - 0.20 - y.abs()
        on = x > self.start[i][lead] - 0.30
        return torch.where(on, torch.minimum(out, edge), out)

    def moving(self, x, y, h, ahead: float) -> torch.Tensor:
        """Clearance (n, k) to walkers that keep their velocity for `ahead` seconds."""
        out = torch.full_like(x, 9.0)
        for m in [] if self.mob is None else self.mob.unbind(1):
            for s in SPINE:
                dx = (x + s * h.cos() - m[:, :1] - m[:, 4:5] * ahead).abs() - m[:, 2:3]
                dy = (y + s * h.sin() - m[:, 1:2] - m[:, 5:6] * ahead).abs() - m[:, 3:4]
                out = torch.minimum(out, torch.hypot(dx.clamp_min(0), dy.clamp_min(0)) - RADIUS)
        return out

    def _times(self) -> Tuple[List[Tuple[int, int, int]], torch.Tensor]:
        moves = [m for m in itertools.product((-1, 0, 1), repeat=3) if any(m)]
        t = torch.zeros(len(moves), 2, self.nh, device=self.dev)
        for k, (a, b, w) in enumerate(moves):
            c, s = self.gh.cos(), self.gh.sin()
            bx, by = self.cell * (a * c + b * s), self.cell * (b * c - a * s)
            turn = w * 2 * math.pi / self.nh / 0.6
            fx = torch.where(bx > 0, bx / 0.5, bx / 0.16)
            t[k, 0] = (fx.square() + (by / 0.2).square() + turn**2).sqrt()
            t[k, 1] = (fx.square() + (by / 0.08).square() + (2 * turn) ** 2).sqrt()
            t[k, 1] = t[k, 1] * (1 + 3 * s.abs() + 6 * (c < 0))
        return moves, t

    def _spread(self, V, times, moves, mult, stair, free) -> torch.Tensor:
        for it in range(260):
            old = V
            P = F.pad(V, (1, 1, 1, 1), value=1e4)
            for (a, b, w), t in zip(moves, times):
                q = P.roll(-w, 1) if w else P
                q = q[:, :, 1 + a : 1 + a + V.shape[2], 1 + b : 1 + b + V.shape[3]]
                dt = torch.where(stair, t[1][None, :, None, None], t[0][None, :, None, None])
                V = torch.minimum(V, q + dt * mult)
            V = torch.where(free, V, 1e4)
            if it % 10 == 9 and torch.equal(V, old):
                break
        return V

    def _solve(self, i, known: bool = False):
        i = i.to(self.dev)
        h, x, y = torch.meshgrid(self.gh, self.gx, self.gy, indexing="ij")
        X, Y, H = (q[None].expand(len(i), *q.shape) for q in (x, y, h))
        c = self.clearance(i, X, Y, H)
        s4 = (slice(None), None, None, None)
        stair = (X > self.start[i][s4] - 0.35) & (X < self.top[i][s4] + 0.30)
        mult = 1 + 12 * (F.relu(0.24 - c) / 0.24).square() + 40 * (c < 0.03)
        moves, times = self._times()
        gap = torch.hypot(X - self.goal[i, 0][s4], Y - self.goal[i, 1][s4])
        # Hard reachability from the spawn pose.
        start = (torch.hypot(X, Y) < 0.08) & (H == 0)
        reach = c >= HARD
        if not known:
            reach = self._spread(torch.where(start, 0.0, 1e4), times, moves, torch.ones_like(c), stair & False, reach) < 1e3
        goal = reach & (gap < 0.19)
        ok = goal.flatten(1).any(1)
        # Closed route: hold a square stance facing the barrier, clear of the last step.
        wait = reach & (c >= 0.30) & (H == 0) & ((X < self.start[i][s4] - 0.35) | (X > self.top[i][s4] + 0.12))
        d = torch.where(wait, gap, 1e4).flatten(1).argmin(1)
        px, py = X.flatten(1).gather(1, d[:, None]), Y.flatten(1).gather(1, d[:, None])
        near = torch.hypot(X - px[..., None, None], Y - py[..., None, None]) < 0.09
        turn = torch.atan2(H.sin(), H.cos()).abs() < 0.45
        target = torch.where(ok[s4], goal, near & turn)
        V = self._spread(torch.where(target, 0.0, 1e4), times, moves, mult, stair, c > -0.09)
        return V.clamp_max(BIG).half(), ok, torch.cat([px, py], 1)

    def value(self, x, y, h) -> torch.Tensor:
        """Interpolated time-to-go for (n, k) poses."""
        u = ((x - self.x0) / self.cell).clamp(0, len(self.gx) - 1.01)
        v = ((y - self.y0) / self.cell).clamp(0, len(self.gy) - 1.01)
        w = (h / (2 * math.pi / self.nh)) % self.nh
        i = torch.arange(self.n, device=self.dev)[:, None]
        U, Q, W = u.long(), v.long(), w.long() % self.nh
        fu, fv, fw = u - U, v - Q, w - w.floor()
        out = 0.0
        for a, b, c in itertools.product((0, 1), repeat=3):
            wt = (fu if a else 1 - fu) * (fv if b else 1 - fv) * (fw if c else 1 - fw)
            out = out + wt * self.V[i, (W + c) % self.nh, U + a, Q + b].float()
        return out

    def costs(self, pos, yaw, vel, speed: float = 1.0):
        """Look-ahead cost in seconds of every candidate, the candidates and the forward scale."""
        n, i = self.n, torch.arange(self.n, device=self.dev)
        now_at = (pos[:, :1], pos[:, 1:2], yaw[:, None])
        here = self.clearance(i, *now_at).minimum(self.moving(*now_at, 0.0))
        k = self.cands[None].repeat(n, 1, 1)
        # Slow down beside obstacles. They leave the forward camera view while passing.
        k[..., 0] *= speed * (here / 0.18).clamp(0.55, 1.0)
        cost = 0.03 * (k[..., :2].norm(dim=2) + 0.4 * k[..., 2].abs())
        for span, weight in ((0.45, 0.35), (0.9, 0.65)):
            m = 0.17 * vel[:, None] + (span - 0.17) * k
            mid = yaw[:, None] + m[..., 2] / 2
            x = pos[:, :1] + mid.cos() * m[..., 0] - mid.sin() * m[..., 1]
            y = pos[:, 1:2] + mid.sin() * m[..., 0] + mid.cos() * m[..., 1]
            h = yaw[:, None] + m[..., 2]
            c = self.clearance(i, x, y, h).minimum(self.moving(x, y, h, span) - 0.05)
            cost = cost + weight * self.value(x, y, h) + 1.5 * F.relu(0.05 - c) / 0.05 + 8 * (c < 0.0)
        if self.mob is not None:
            m = 0.17 * vel[:, None] + 1.5 * k
            x = pos[:, :1] + yaw[:, None].cos() * m[..., 0] - yaw[:, None].sin() * m[..., 1]
            y = pos[:, 1:2] + yaw[:, None].sin() * m[..., 0] + yaw[:, None].cos() * m[..., 1]
            cost = cost + 2.0 * F.relu(0.15 - self.moving(x, y, yaw[:, None] + m[..., 2], 1.6)) / 0.15
        return cost, k, speed * (here / 0.18).clamp(0.55, 1.0)[:, 0]

    def act(self, pos, yaw, vel, speed: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return velocity targets and current time-to-go. vel is body (vx, vy, wz)."""
        i = torch.arange(self.n, device=self.dev)
        cost, k, _ = self.costs(pos, yaw, vel, speed)
        p = (-(cost - cost.amin(1, keepdim=True)) / 0.03).softmax(1)
        now = self.value(pos[:, :1], pos[:, 1:2], yaw[:, None])[:, 0]
        v = (p[..., None] * k).sum(1)
        # The locomotion policy stands still below about 0.1 m/s and 0.17 rad/s.
        weak = (v[:, :2].norm(dim=1) < 0.13) & (v[:, 2].abs() < 0.24)
        v = torch.where(weak[:, None], k[i, cost.argmin(1)], v)
        return torch.where((~self.open & (now < 0.12))[:, None], 0.0, v), now
