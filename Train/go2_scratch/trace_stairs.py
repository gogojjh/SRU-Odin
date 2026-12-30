"""Follow single robots that start in front of the stairs with a goal on the platform."""

import sys

import numpy as np
import torch

import encoders
from env import KINDS, Go2World
from exam import policy
from world import World, make_scenes


def main(path: str, encoder: str) -> None:
    d = "cuda:0"
    rows = [r for r in make_scenes(9001, 6000) if KINDS[r["kind"]] == "platforms"]
    rows = [r for r in rows if abs(r["pairs"][0][5]) > 0.05 and r["pairs"][0][0] == 0 and r["pairs"][0][1] == 0]
    for r in rows:
        r["pairs"][:] = r["pairs"][0]
    w = World(rows, d)
    n = min(len(rows), 600)
    e = Go2World(w, n, encoders.frozen(encoder, d, (40, 64)), lambda x: torch.zeros(len(x), 3136, device=d), 3)
    e.scene = torch.arange(n, device=d)
    draw = torch.randint
    torch.randint = lambda hi, size, **k: torch.arange(n, device=d) if size == (n,) and hi == w.n else draw(hi, size, **k)
    e._reset(torch.arange(n, device=d))
    torch.randint = draw
    e.par["freeze_at"][:] = 1e6
    e._reset = lambda ids: None
    act, h = policy(path, None), torch.zeros(n, 512, device=d)
    obs, live = e._observe()["policy"], torch.ones(n, dtype=torch.bool, device=d)
    won, log, reward = torch.zeros(n, device=d), [], torch.zeros(n, device=d)
    for t in range(300):
        raw, h, _ = act(torch.cat([obs[:, :16], obs[:, 19:]], 1), h, h)
        log.append(torch.cat([e.pos, e.yaw[:, None], e.ground[:, None], e.left[:, None], raw.tanh(), e.impact[:, None] if t else e.yaw[:, None] * 0], 1).cpu())
        obs, r, done, _ = e.step(raw)
        reward += r * live
        won = torch.where(live & (done > 0), e.success.float(), won)
        live &= done == 0
    log = torch.stack(log).numpy()
    print("in front of the stairs:", n, "reached", float(won.mean()))
    has = torch.tensor([r["z"].max() for r in rows[:n]])
    width = torch.tensor([float((r["z"] > 0.01).any(0).sum() * 0.05) for r in rows[:n]])
    for a, b in ((0.9, 1.4), (1.4, 3.2)):
        m = (width >= a) & (width < b)
        print("width", a, b, int(m.sum()), "reached %.2f" % won.cpu()[m].mean())
    for i in torch.nonzero(won == 0)[:6, 0].tolist():
        p = rows[i]["pairs"][0]
        z = rows[i]["z"]
        x0 = -4 + 0.05 * int(np.argmax((z > 0.01).any(1)))
        print("fail", i, "goal", p[3:6].round(2), "stairs start x %.2f width %.2f height %.2f" % (x0, width[i], has[i]))
        for t in list(range(0, 40, 4)) + [60, 100, 200, 299]:
            q = log[t, i]
            print("   t%5.1f x %.2f y %.2f yaw %.2f z %.2f left %.2f | cmd %.2f %.2f %.2f impact %.2f" % (t * 0.2, *q[:5], *q[5:8], q[8]))


if __name__ == "__main__":
    with torch.no_grad():
        main(*sys.argv[1:])
