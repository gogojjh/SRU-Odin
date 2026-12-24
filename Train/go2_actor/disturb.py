"""Moving obstacles and sensor faults shared by training and evaluation. Simulation only."""

from typing import Dict, List

import torch

STEP = 0.2  # policy period, s
FAR = 90.0


def walkers_of(case: Dict) -> List[Dict]:
    return case.get("movers") or ([case["mover"]] if "mover" in case else [])


def static_walls(cases: List[Dict]) -> List[Dict]:
    """Layouts for the planner: no moving boxes and nothing the robot walks under."""
    out = []
    for c in cases:
        skip = {m["box"] for m in walkers_of(c)}
        out.append(dict(c, boxes=[b for k, b in enumerate(c["boxes"]) if k not in skip and (c.get("terrain") or b[0][2] < 0.8)]))
    return out


class Walkers:
    """Straight constant-speed motion with a start delay and a travel limit."""

    def __init__(self, cases: List[Dict]):
        rows = [(i, m) for i, c in enumerate(cases) for m in walkers_of(c)]
        T = lambda x: torch.tensor(x, device="cuda").float()
        self.n = len(cases)
        self.env, self.box = [i for i, _ in rows], [m["box"] for _, m in rows]
        if not rows:
            return
        self.vel = T([m["vel"] for _, m in rows])
        self.delay = T([m["delay"] for _, m in rows])
        self.span = T([m["travel"] for _, m in rows]) / self.vel.norm(dim=1)
        b = T([cases[i]["boxes"][m["box"]] for i, m in rows])[:, :, :2]
        self.mid, self.half = b.mean(1), (b[:, 1] - b[:, 0]) / 2
        count, self.slot = [0] * self.n, []
        for i in self.env:
            self.slot.append(count[i])
            count[i] += 1
        self.width = max(count)

    def offset(self, t: float) -> torch.Tensor:
        return self.vel * (t - self.delay).clamp_min(0).minimum(self.span)[:, None]

    def state(self, t: float):
        """(n, k, 6): centre, half size and velocity. None without moving obstacles."""
        if not self.env:
            return None
        out = torch.full((self.n, self.width, 6), 0.0, device="cuda")
        out[..., :2] = FAR
        going = ((t >= self.delay - 0.4) & (t < self.delay + self.span)).float()[:, None]
        out[self.env, self.slot] = torch.cat([self.mid + self.offset(t), self.half, self.vel * going], 1)
        return out

    def move(self, boxes, home, t: float) -> None:
        """Shift the ray-cast copies of the moving boxes."""
        if not self.env:
            return
        for j in set(self.box):
            boxes[j] = home[j].clone()
        for e, j, o in zip(self.env, self.box, self.offset(t)):
            boxes[j][e, :, :2] += o


class Movers:
    """Move the simulated kinematic boxes by a few millimetres at every physics step."""

    def __init__(self, rig, walkers: Walkers):
        self.walk, self.k = walkers, None
        if not walkers.env:
            return
        view = rig.world.physics_sim_view.create_rigid_body_view("/World/Box_*")
        slot = {p.split("/")[-1]: i for i, p in enumerate(view.prim_paths)}
        self.ids = torch.tensor([slot[f"Box_{e}_{b}"] for e, b in zip(walkers.env, walkers.box)], dtype=torch.int32, device="cuda")
        self.view, self.home = view, view.get_transforms().clone()
        step = rig.world.step

        def moved(render=False):
            if self.k is not None:
                self.k += 1
                pose = self.home.clone()
                pose[self.ids.long(), :2] += walkers.offset(self.k * 0.005)
                view.set_transforms(pose, self.ids)
            step(render=render)

        rig.world.step = moved

    def rewind(self) -> None:
        self.k = None
        if self.walk.env:
            self.view.set_transforms(self.home, self.ids)

    def go(self) -> None:
        self.k = 0

    def error(self) -> float:
        """Largest gap between commanded and simulated obstacle position, m."""
        if not self.walk.env:
            return 0.0
        ids = self.ids.long()
        want = self.home[ids, :2] + self.walk.offset(self.k * 0.005)
        return float((self.view.get_transforms()[ids, :2] - want).norm(dim=1).max())


class Faults:
    """Per-scene sensor faults from case["sensor"].

    dropout, blackout and latency may be combined with kind "mix". range, patches,
    pitch and odomnoise exist only for held-out evaluation.
    """

    def __init__(self, cases: List[Dict], seed: int = 4242):
        self.rng = torch.Generator("cuda").manual_seed(seed)
        self.rng2 = torch.Generator("cuda").manual_seed(seed + 1)
        f = [c.get("sensor") or {} for c in cases]
        kind = lambda *k: torch.tensor([q.get("kind") in k for q in f], device="cuda")
        T = lambda k, d: torch.tensor([float(q.get(k, d)) for q in f], device="cuda")
        self.rate = T("rate", 0) * kind("dropout", "mix")
        self.dark = kind("blackout", "mix")
        self.first, self.every, self.length = T("first", 1e6), T("every", 1e6), T("length", 0)
        self.late = kind("latency") | (kind("mix") & T("late", 0).bool())
        self.cap = torch.where(kind("range"), T("cap", 99), 99.0)
        self.hole = T("hole", 0) * kind("patches")
        self.pitch = torch.deg2rad(T("pitch", 0) * kind("pitch"))
        self.sigma = T("sigma", 0) * kind("odomnoise")
        self.before = self.sent = None
        self.extra = bool((kind("range", "patches") | (self.sigma > 0)).any())
        self.any = any(f)

    def tilt(self, R: torch.Tensor) -> torch.Tensor:
        """Camera attitude error about the body y axis."""
        if not self.pitch.any():
            return R
        c, s, o = self.pitch.cos(), self.pitch.sin(), torch.zeros_like(self.pitch)
        return R @ torch.stack([c, o, s, o, o + 1, o, -s, o, c], 1).view(-1, 3, 3)

    def see(self, img: torch.Tensor, t: int) -> torch.Tensor:
        if not self.any:
            return img
        wide = lambda q: q[:, None, None, None]
        before = img if self.before is None else self.before
        phase = (t - self.first) % self.every
        dark = self.dark & (t >= self.first) & (phase < self.length)
        lost = torch.rand(img.shape, device="cuda", generator=self.rng) < wide(self.rate)
        seen = torch.where(wide(self.late), before, img)
        seen = seen.masked_fill(lost, 0.0).masked_fill(wide(dark), 0.0)
        self.before = img
        if self.extra:
            seen = seen.masked_fill(seen > wide(self.cap), 0.0)
            hole = torch.rand(len(img), 1, 5, 8, device="cuda", generator=self.rng2) < wide(self.hole)
            seen = seen.masked_fill(hole.repeat_interleave(8, 2).repeat_interleave(8, 3), 0.0)
        return seen

    def odom(self, v: torch.Tensor) -> torch.Tensor:
        if not self.sigma.any():
            return v
        return v + self.sigma[:, None] * torch.randn(v.shape, device="cuda", generator=self.rng2)

    def drive(self, cmd: torch.Tensor) -> torch.Tensor:
        """Command that reaches the legs, one period late for delayed scenes."""
        old = torch.zeros_like(cmd) if self.sent is None else self.sent
        self.sent = cmd
        return torch.where(self.late[:, None], old, cmd)


class Drift:
    """Scripted opening from case["drift"]: rows of (vx, vy, wz, steps) in m/s, rad/s and policy steps.

    It walks the robot off the stair axis before the policy takes over, as when a
    stair is approached from the side. Scenes without the field are untouched.
    """

    def __init__(self, cases: List[Dict]):
        rows = [c.get("drift") or [] for c in cases]
        steps = max(sum(int(r[3]) for r in q) for q in rows)
        self.cmd = torch.zeros(steps, len(cases), 3, device="cuda")
        self.on = torch.zeros(steps, len(cases), dtype=torch.bool, device="cuda")
        for i, q in enumerate(rows):
            t = 0
            for vx, vy, wz, k in q:
                self.cmd[t : t + int(k), i] = torch.tensor([vx, vy, wz], device="cuda")
                self.on[t : t + int(k), i] = True
                t += int(k)

    def apply(self, raw: torch.Tensor, t: int):
        """Replace the policy output while the opening lasts. Returns the output and who is led."""
        if t >= len(self.on):
            return raw, torch.zeros(len(raw), dtype=torch.bool, device=raw.device)
        from locomotion_teacher import drive  # speed limit of the policy under test

        v = self.cmd[t]
        fwd = torch.where(v[:, :1] > 0, v[:, :1] / (1.1 * drive[0]), v[:, :1] / drive[0])
        led = torch.cat([fwd, v[:, 1:2] / 0.27, v[:, 2:] / 0.765], 1).clamp(-0.95, 0.95).atanh()
        return torch.where(self.on[t][:, None], led, raw), self.on[t]
