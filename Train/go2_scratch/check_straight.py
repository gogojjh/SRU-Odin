"""Closed loop: goal straight ahead on an empty floor, nominal robot. How far does it leave the line?

usage: check_straight.py ENCODER.pth CHECKPOINT.pt ...
"""

import sys

import numpy as np
import torch

import encoders
from env import Go2World
from exam import policy
from scenes import mesh, scene
from world import World


def main(encoder: str, *paths: str) -> None:
    d, n = "cuda:0", 256
    rng, rows = np.random.default_rng(0), []
    from scenes import NX, NY

    for k in range(64):
        c = scene(10.0, 0.0, [])
        c["room"] = 14.0
        flat = np.zeros((NX, NY), np.float32)
        p = np.tile(np.array([0, 0, 0, 10, 0, 0, 0, 10], np.float32), (6, 1))
        rows.append(dict(kind=4, room=14.0, pairs=p, route=np.zeros((6, NX // 2, NY // 2), np.float16), movers=np.zeros((2, 11), np.float32), tri=mesh(rng, c), z=flat, top=flat, flags=flat.astype(np.uint8)))
    for path in paths:
        e = Go2World(World(rows, d), n, encoders.frozen(encoder, d, (40, 64)), lambda x: torch.zeros(len(x), 3136, device=d), 1)
        q = e.par
        for k in ("crab", "veer", "turn_slip", "side_push", "side_turn", "tilt", "offset"):
            q[k].zero_()
        q["gain"][:] = torch.tensor([0.77, 0.62, 0.78], device=d)
        q["freeze_at"][:], e.has_yaw[:], e.yaw[:] = 1e6, 0, 0
        e._reset = lambda ids: None
        act, h, obs, track, cmd = policy(path, None), torch.zeros(n, 512, device=d), e._observe()["policy"], [], []
        for _ in range(110):
            raw, h, _ = act(obs, h, h)
            track.append(torch.cat([e.pos, e.yaw[:, None]], 1).clone())
            cmd.append(raw.tanh() * e.limit)
            obs = e.step(raw)[0]
        t, u = torch.stack(track), torch.stack(cmd)
        on = (t[..., 0] > 0.3) & (t[..., 0] < 9.0)
        off = torch.where(on, t[..., 1].abs(), 0.0).amax(0)
        print(path.split("/")[-2], path.split("/")[-1], "sideways offset over 9 m: median %.2f p95 %.2f, mean signed %+.2f | mean turn command %+.3f, |turn| %.3f rad/s, |side| %.3f m/s | reached 9 m %.2f" % (off.median(), off.quantile(0.95), t[..., 1][on].mean(), u[..., 2][on].mean(), u[..., 2][on].abs().mean(), u[..., 1][on].abs().mean(), (t[..., 0].amax(0) > 9).float().mean()), flush=True)


if __name__ == "__main__":
    with torch.no_grad():
        main(*sys.argv[1:])
