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
VX = float(os.getenv("SRU_VX", "1.5"))  # forward speed limit of the command calibration, m/s
drive = [VX]  # limit applied to policy outputs; older policies are evaluated at their own
SCALE = (1.1 * VX, 0.27, 0.765)
BRAKE = 1.5  # deceleration behind the clearance speed limit, m/s^2
STAIR = 0.8  # speed limit on steps and slopes, m/s
HARD = 0.05  # required clearance of a planned route, m
BIG = 90.0
YIELD = 0.40  # preferred clearance to predicted walkers, m
NEAR = 0.10  # preferred clearance during a step, m
LAG = 0.2  # command filter and leg response, s
# Candidate body velocities vx, vy, wz.
AXES = ([-0.24, -0.16, 0, 0.15, 0.3, 0.5, 0.75, 1.0, 1.25, 1.5], [-0.24, -0.16, 0, 0.16, 0.24], [-0.6, -0.3, 0, 0.3, 0.6])
GRID = dict(xs=(-3.6, 346), ys=(-4.6, 185))  # covers goals beside and behind the start and long runs
SHORT = 226  # grid columns that are enough for goals within 7 m


def to_raw(v: torch.Tensor) -> torch.Tensor:
    """Invert the fixed Go2 command calibration."""
    fwd = torch.where(v[..., :1] > 0, v[..., :1] / SCALE[0], v[..., :1] / VX)
    rest = v[..., 1:] / v.new_tensor(SCALE[1:])
    return torch.cat([fwd, rest], -1).clamp(-0.95, 0.95).atanh()


def command(raw: torch.Tensor) -> torch.Tensor:
    """Go2 command calibration of the deployed node at the speed limit drive[0]."""
    a, b, c = raw.tanh().unbind(1)
    return torch.stack((torch.where(a > 0, (a * 1.1).clamp_max(1.0), a) * drive[0], 0.27 * b, 0.765 * c), 1)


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
        self.down = T([bool(t and t.get("down")) for t in ter]).bool()
        self.start = T([t["start"] if t else 50.0 for t in ter])
        self.top = T([t["top"] if t else 60.0 for t in ter])
        self.half = T([t["width"] / 2 if t else 9.0 for t in ter])
        self.goal = T([c["targets"][0] for c in cases])
        self.part = torch.arange(self.n, device=self.dev)
        self.mob = None  # moving boxes at the current step, see disturb.Walkers.state
        # The solve takes minutes on large grids and scene files are reused often.
        keep = [[c["boxes"], c["targets"], c.get("terrain")] for c in cases]
        name = lambda version: hashlib.sha256(json.dumps([keep, cell, headings, xs, ys, VX, BRAKE, STAIR, version]).encode()).hexdigest()[:20] + ".pt"
        store = Path(os.environ["GO2_PLAN_CACHE"]) / name(4) if os.getenv("GO2_PLAN_CACHE") else None
        # Version 3 treated the floor beside a platform as outside. Scenes without terrain are unchanged and reused.
        prior = Path(os.getenv("GO2_PLAN_PRIOR", "/nonexistent")) / name(3)
        if store and store.exists():
            self.V, self.open, self.rest = torch.load(store, map_location=self.dev, weights_only=True)
        else:
            todo = torch.ones(len(cases), dtype=torch.bool)
            if prior.exists():
                self.V, self.open, self.rest = torch.load(prior, map_location=self.dev, weights_only=True)
                todo = torch.tensor([bool(c.get("terrain")) for c in cases])
            # Generated scenes were already checked for a route, so one solve is enough.
            known = torch.tensor([c.get("family") in ("blocks", "rooms", "walkers", "halls") for c in cases])
            far = torch.tensor([c["targets"][0][0] > 6.95 or bool(c.get("terrain") and c["terrain"]["finish"] > 7.9) for c in cases])
            jobs = [(i, k, f) for k in (True, False) for f in (False, True) for i in torch.where((known == k) & (far == f) & todo)[0].split(24) if len(i)]
            if jobs:
                order = torch.cat([i for i, _, _ in jobs]).to(self.dev)
                parts = [self._solve(i, k, nx if f else min(nx, SHORT)) for i, k, f in jobs]
                new = [torch.cat([p[k] for p in parts]) for k in range(3)]
                if prior.exists():
                    self.V[order], self.open[order], self.rest[order] = new
                else:
                    self.V, self.open, self.rest = (q[order.argsort()] for q in new)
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
        out, wall = torch.full_like(x, 9.0), torch.full_like(x, 9.0)
        down, half = self.down[i][lead], self.half[i][lead]
        # Platform body along x: from the first riser on, or up to the last one when walking down.
        lo = torch.where(down, -BIG, self.start[i][lead])
        hi = torch.where(down, self.top[i][lead], BIG)
        for s in SPINE:
            px, py = x + s * h.cos(), y + s * h.sin()
            for k in range(self.box.shape[1]):
                b = self.box[i, k]
                dx = px - px.clamp(b[:, 0, 0][lead], b[:, 1, 0][lead])
                dy = py - py.clamp(b[:, 0, 1][lead], b[:, 1, 1][lead])
                out = torch.minimum(out, torch.hypot(dx, dy) - RADIUS)
            wall = torch.minimum(wall, torch.hypot(px - px.clamp(lo, hi), F.relu(py.abs() - half)) - RADIUS)
        # The evaluation counts the trunk centre outside half width - 0.20 as leaving.
        edge = half - 0.20 - y.abs()
        on = torch.where(down, x < self.top[i][lead] + 0.30, x > self.start[i][lead] - 0.30)
        # Beside the platform the robot stands on the floor and the platform is a wall.
        # Without this the floor there has no route and no meaningful label.
        return torch.where(on, torch.minimum(out, torch.where(y.abs() > half, wall, edge)), out)

    def moving(self, x, y, h, ahead: float) -> torch.Tensor:
        """Clearance (n, k) to walkers that keep their velocity for `ahead` seconds."""
        out = torch.full_like(x, 9.0)
        for m in [] if self.mob is None else self.mob.unbind(1):
            for s in SPINE:
                dx = (x + s * h.cos() - m[:, :1] - m[:, 4:5] * ahead).abs() - m[:, 2:3]
                dy = (y + s * h.sin() - m[:, 1:2] - m[:, 5:6] * ahead).abs() - m[:, 3:4]
                out = torch.minimum(out, torch.hypot(dx.clamp_min(0), dy.clamp_min(0)) - RADIUS)
        return out

    def limit(self, c, x, gap) -> torch.Tensor:
        """Forward speed that still stops in the clearance, is slow on steps and settles at the goal."""
        lead = (slice(None),) + (None,) * (x.dim() - 1)
        i = self.part
        v = (2 * BRAKE * F.relu(c - 0.02)).sqrt().clamp(0.35, VX)
        stair = (x > self.start[i][lead] - 0.5) & (x < self.top[i][lead] + 0.3)
        v = torch.where(stair, v.clamp_max(STAIR), v)
        return torch.minimum(v, 0.45 + 1.2 * F.relu(gap - 0.25))

    def _times(self, inv: torch.Tensor, stair: torch.Tensor) -> Tuple[List[Tuple[int, int, int]], List[torch.Tensor]]:
        """Duration of every lattice move. inv is the inverse forward speed at each pose."""
        moves = [m for m in itertools.product((-1, 0, 1), repeat=3) if any(m)]
        out, wide = [], (None, slice(None), None, None)
        for a, b, w in moves:
            c, s = self.gh.cos(), self.gh.sin()
            bx, by = self.cell * (a * c + b * s), self.cell * (b * c - a * s)
            turn = w * 2 * math.pi / self.nh / 0.6
            fx = torch.where((bx > 0)[wide], bx[wide] * inv, (bx / 0.16)[wide]).square()
            flat = (fx + ((by / 0.2).square() + turn**2)[wide]).sqrt()
            step = (fx + ((by / 0.08).square() + (2 * turn) ** 2)[wide]).sqrt() * (1 + 3 * s.abs() + 6 * (c < 0))[wide]
            out.append(torch.where(stair, step, flat).half())
        return moves, out

    def _spread(self, V, times, moves, mult, free) -> torch.Tensor:
        for it in range(420):
            old = V
            P = F.pad(V, (1, 1, 1, 1), value=1e4)
            for (a, b, w), t in zip(moves, times):
                q = P.roll(-w, 1) if w else P
                q = q[:, :, 1 + a : 1 + a + V.shape[2], 1 + b : 1 + b + V.shape[3]]
                V = torch.minimum(V, q + t * mult)
            V = torch.where(free, V, 1e4)
            if it % 10 == 9 and torch.equal(V, old):
                break
        return V

    def _solve(self, i, known: bool, nx: int):
        i = self.part = i.to(self.dev)
        h, x, y = torch.meshgrid(self.gh, self.gx[:nx], self.gy, indexing="ij")
        X, Y, H = (q[None].expand(len(i), *q.shape) for q in (x, y, h))
        c = self.clearance(i, X, Y, H)
        s4 = (slice(None), None, None, None)
        stair = (X > self.start[i][s4] - 0.35) & (X < self.top[i][s4] + 0.30)
        on = torch.where(self.down[i][s4], X < self.top[i][s4] + 0.30, X > self.start[i][s4] - 0.30)
        stair = stair & ~(on & (Y.abs() > self.half[i][s4]))  # the floor beside the platform is flat
        mult = 1 + 12 * (F.relu(0.24 - c) / 0.24).square() + 40 * (c < 0.03)
        gap = torch.hypot(X - self.goal[i, 0][s4], Y - self.goal[i, 1][s4])
        moves, times = self._times(self.limit(c, X, gap).reciprocal(), stair)
        # Hard reachability from the spawn pose.
        start = (torch.hypot(X, Y) < 0.08) & (H == 0)
        reach = c >= HARD
        if not known:
            reach = self._spread(torch.where(start, 0.0, 1e4), times, moves, torch.ones_like(c), reach) < 1e3
        goal = reach & (gap < 0.19)
        ok = goal.flatten(1).any(1)
        # Closed route: hold a square stance facing the barrier, clear of the last step.
        wait = reach & (c >= 0.30) & (H == 0) & ((X < self.start[i][s4] - 0.35) | (X > self.top[i][s4] + 0.12)) & ~(on & (Y.abs() > self.half[i][s4]))
        d = torch.where(wait, gap, 1e4).flatten(1).argmin(1)
        px, py = X.flatten(1).gather(1, d[:, None]), Y.flatten(1).gather(1, d[:, None])
        near = torch.hypot(X - px[..., None, None], Y - py[..., None, None]) < 0.09
        turn = torch.atan2(H.sin(), H.cos()).abs() < 0.45
        target = torch.where(ok[s4], goal, near & turn)
        V = self._spread(torch.where(target, 0.0, 1e4), times, moves, mult, c > -0.09)
        V = F.pad(V.clamp_max(BIG).half(), (0, 0, 0, len(self.gx) - nx), value=BIG)
        return V, ok, torch.cat([px, py], 1)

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
        self.part = i
        aim = torch.where(self.open[:, None], self.goal, self.rest)
        k = self.cands[None].repeat(n, 1, 1)
        away = lambda x, y: torch.hypot(x - aim[:, :1], y - aim[:, 1:2])
        # Finer forward steps where the speed limit is low.
        scale = speed * (1.3 * self.limit(here, pos[:, :1], away(*now_at[:2])) / VX).clamp(0.3, 1.0)
        k[..., 0] = torch.where(k[..., 0] > 0, k[..., 0] * scale, k[..., 0])
        cost = 0.03 * (k[..., :2].norm(dim=2) + 0.4 * k[..., 2].abs())
        for span, weight in ((0.45, 0.35), (0.9, 0.65)):
            m = LAG * vel[:, None] + (span - LAG) * k
            mid = yaw[:, None] + m[..., 2] / 2
            x = pos[:, :1] + mid.cos() * m[..., 0] - mid.sin() * m[..., 1]
            y = pos[:, 1:2] + mid.sin() * m[..., 0] + mid.cos() * m[..., 1]
            h = yaw[:, None] + m[..., 2]
            c = self.clearance(i, x, y, h).minimum(self.moving(x, y, h, span) - 0.05)
            fast = F.relu(k[..., 0] - speed * self.limit(c, x, away(x, y)))
            cost = cost + weight * (self.value(x, y, h) + 2.0 * fast) + 1.5 * F.relu(NEAR - c) / NEAR + 8 * (c < 0.0)
        if self.mob is not None:
            # Yield early: the student sees a walker late and knows neither its speed nor its path.
            for ahead in (1.0, 1.8, 2.6):
                m = LAG * vel[:, None] + ahead * k
                x = pos[:, :1] + yaw[:, None].cos() * m[..., 0] - yaw[:, None].sin() * m[..., 1]
                y = pos[:, 1:2] + yaw[:, None].sin() * m[..., 0] + yaw[:, None].cos() * m[..., 1]
                cost = cost + 1.2 * F.relu(YIELD - self.moving(x, y, yaw[:, None] + m[..., 2], ahead)) / YIELD
        # A thin wall may lie between the start and the end of a fast step.
        m = LAG * vel[:, None] + 0.4 * k
        x = pos[:, :1] + yaw[:, None].cos() * m[..., 0] - yaw[:, None].sin() * m[..., 1]
        y = pos[:, 1:2] + yaw[:, None].sin() * m[..., 0] + yaw[:, None].cos() * m[..., 1]
        cost = cost + 8 * (self.clearance(i, x, y, yaw[:, None] + m[..., 2]) < 0.0)
        return cost, k, scale[:, 0]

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
