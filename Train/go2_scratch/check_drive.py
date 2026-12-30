"""Sanity check: a controller that only walks straight to the goal must solve open scenes and fail in mazes."""

import numpy as np
import torch

import encoders
from env import KINDS, Go2World, turn, wrap
from world import World, make_scenes


def main() -> None:
    w = World(make_scenes(77, 1024))
    zero = lambda k: (lambda x: torch.zeros(len(x), k, device=x.device))
    e = Go2World(w, 1024, zero(2560), zero(3136), 3)
    e.par["freeze_at"][:] = 1e6
    won = {k: [0, 0, 0] for k in KINDS}
    speed, frames = [], []
    for t in range(330):
        gap = turn(e.goal[:, :2] - e.pos, -e.yaw)
        d, a = gap.norm(dim=1), torch.atan2(gap[:, 1], gap[:, 0])
        last = e.has_yaw * (d < 0.4)
        a = torch.where(last > 0, wrap(e.goal_yaw - e.yaw), a * (d > 0.3))
        v = (1.2 * d).clamp(max=1.3) * (a.abs() < 0.5) * (d > 0.12) * (1 - last * (d < 0.25).float())
        act = torch.stack([(v / 1.5).clamp(-0.95, 0.95).atanh(), 0 * v, (1.5 * a / 0.9).clamp(-0.95, 0.95).atanh()], 1)
        kind = w.kind[e.scene].clone()
        if t in (3, 12, 25):
            frames.append((e.image[:8].cpu().numpy(), e.noise(e.image)[:8].cpu().numpy(), kind[:8].cpu().numpy()))
        _, r, done, ex = e.step(act)
        # successes are read from the statistics below
        speed.append(float(e.moved.mean()))
    print({k: round(float(v), 3) for k, v in e.log.items()})
    print("speed", np.mean(speed))
    np.savez("/pfs/pfs-ahGxdf/data/jiaojianhao/workshop_pro6000/sru_scratch/logs/frames.npz", clean=np.stack([f[0] for f in frames]), noisy=np.stack([f[1] for f in frames]), kind=np.stack([f[2] for f in frames]), top=w.top[:12].float().cpu().numpy(), pairs=w.pairs[:12].cpu().numpy(), mk=w.kind[:12].cpu().numpy())


if __name__ == "__main__":
    main()
