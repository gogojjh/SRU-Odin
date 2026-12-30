"""Print commands of single robots on open floors: oscillation, spinning or steady walking?"""

import sys

import torch

import encoders
from env import KINDS, Go2World, turn
from exam import policy
from world import World, make_scenes


def main(path: str, encoder: str) -> None:
    d, n = "cuda:0", 256
    w = World([r for r in make_scenes(9001, 6000) if KINDS[r["kind"]] == "open_floor"], d)
    e = Go2World(w, n, encoders.frozen(encoder, d, (40, 64)), lambda x: torch.zeros(len(x), 3136, device=d), 3)
    act, h = policy(path, None), torch.zeros(n, 512, device=d)
    e.par["freeze_at"][:] = 1e6
    e._reset = lambda ids: None
    obs, rows = e._observe()["policy"], []
    for t in range(60):
        raw, h, _ = act(obs, h, h)
        gap = turn(e.goal[:, :2] - e.pos, -e.yaw)
        rows.append(torch.cat([gap.norm(dim=1)[:, None], torch.atan2(gap[:, 1], gap[:, 0])[:, None], raw, e.vel, e.has_yaw[:, None]], 1))
        obs = e.step(raw)[0]
    r = torch.stack(rows)
    far = r[..., 0] > 1.5
    c = r[..., 2:5].tanh()
    print("raw size when far", [round(float(r[..., k].abs()[far].mean()), 2) for k in (2, 3, 4)], "sign changes of wz per second %.2f" % (((c[1:, :, 2] * c[:-1, :, 2] < 0) & far[1:]).float().sum() / far[1:].sum() * 5), "lag %.2f" % (e.par["lag_cmd"] + e.par["lag_image"]).mean())
    for i in range(6):
        print("robot", i, "wants heading" if r[0, i, 8] else "")
        for t in range(0, 40, 2):
            print("  t%4.1f dist %.2f bearing %+.2f | cmd %+.2f %+.2f %+.2f | speed %+.2f %+.2f %+.2f" % (t * 0.2, *r[t, i, :2], *c[t, i], *r[t, i, 5:8]))


if __name__ == "__main__":
    with torch.no_grad():
        main(*sys.argv[1:])
