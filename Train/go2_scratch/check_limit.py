"""Upper bound of the fast world: a controller that reads the route map. Shows scenes that cannot be solved."""

import math
import sys

import torch

from diagnose import N, KINDS
from env import Go2World, turn, wrap
from world import World, make_scenes


def main(only: str = "") -> None:
    d = "cuda:0"
    rows = [r for r in make_scenes(9002, 6000) if not only or KINDS[r["kind"]] in only.split(",")]
    w = World(rows, d)
    zero = lambda k: (lambda x: torch.zeros(len(x), k, device=d))
    e = Go2World(w, N, zero(2560), zero(3136), 5)
    e.depth = lambda row, lag, exact=False: torch.zeros(N, 40, 64, device=d)
    kind, goal, level = w.kind[e.scene].clone(), e.goal.clone(), e.ground.clone()
    e.par["freeze_at"][:] = 1e6
    e._reset = lambda ids: None
    live, code = torch.ones(N, dtype=torch.bool, device=d), torch.zeros(N, dtype=torch.long, device=d)
    a = torch.linspace(-math.pi, math.pi, 49, device=d)[:-1]
    ring = torch.stack([a.cos(), a.sin()], -1) * 0.45
    end = torch.zeros(N, 6, device=d)
    for _ in range(300):
        p = e.pos[:, None] + ring
        cost = torch.stack([w.way(e.scene, e.pair, p[:, k]) for k in range(48)], 1)
        best = cost.argmin(1)
        gap = (e.goal[:, :2] - e.pos).norm(dim=1)
        want = torch.where(gap < 0.6, torch.atan2(e.goal[:, 1] - e.pos[:, 1], e.goal[:, 0] - e.pos[:, 0]), a[best])
        off = wrap(want - e.yaw)
        v = (1.0 * gap).clamp(max=0.7) * (off.abs() < 0.4) * (gap > 0.1)
        raw = torch.stack([(v / 1.5).clamp(-0.95, 0.95).atanh(), 0 * v, (1.8 * off * (gap > 0.1) / 0.9).clamp(-0.95, 0.95).atanh()], 1)
        _, _, done, _ = e.step(raw)
        new = live & (done > 0)
        c = torch.where(e.success, 1, torch.where(e.fell, 4, torch.where(e.impact > 0.75, 2, torch.where(e.touching > 1.5, 3, 5))))
        code = torch.where(new, c, code)
        end = torch.where(new[:, None], torch.cat([e.pos, e.yaw[:, None], e.ground[:, None], gap[:, None], e.impact[:, None]], 1), end)
        live &= ~new
    names = ["none", "reached", "hard hit", "stuck", "fell", "time"]
    for k in range(len(KINDS)):
        m = kind == k
        if m.sum():
            print("%-11s n=%4d" % (KINDS[k], m.sum()), {names[c]: round(float((code[m] == c).float().mean()), 3) for c in range(6) if (code[m] == c).any()})
    up = goal[:, 2] - level
    for i in torch.nonzero((code != 1) & (up.abs() > 0.05))[:14, 0].tolist():
        q = w.pairs[e.scene[i], e.pair[i]]
        print("fail", KINDS[kind[i]], names[code[i]], "up %.2f" % up[i], "start", [round(float(x), 2) for x in q[:3]], "goal", [round(float(x), 2) for x in q[3:6]], "end xy yaw z gap", [round(float(x), 2) for x in end[i]])


if __name__ == "__main__":
    with torch.no_grad():
        main(*sys.argv[1:])
