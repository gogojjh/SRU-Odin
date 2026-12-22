import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from frozen import Actor, Encoder
from sim import D, T, rot
from student import (
    Student,
    batches,
    configure,
    draw,
    dump,
    features,
    locate,
    loss,
    root,
    sample,
)


@torch.no_grad()
def build(a, enc, folder):
    data = np.load(locate(folder) + ".npz")
    cs = json.loads((Path(locate(folder)).parent / "cases.json").read_text())
    ids = [i for i, c in enumerate(cs) if c.get("profile") == "clutter"]
    obs = T(data["state"][:, ids])
    dep = T(data["depth"][:, ids]) * 0.001
    live = T(data["active"][:, ids]).bool()
    pos = T(data["pos"][: len(obs), ids, :2])
    R = T(data["rot"][: len(obs), ids])
    goal = T(data["goal"][ids, :2])
    # Training-only expert uses platform geometry. Collection includes off-expert states.
    front = T([cs[i]["boxes"][-1][0][0] for i in ids])
    width = T([cs[i]["terrain"]["width"] * 0.5 for i in ids])
    direction = T([-cs[i]["sign"] for i in ids])
    openlane = (width > 0.765) & ((goal[:, 0] - front) > 0.65)
    h = c = torch.zeros(len(ids), 512, device=D)
    ret = []
    for t in range(len(obs) - 1):
        z = enc(dep[t])
        _, h, c, _ = a(obs[t], a.visual(z), h, c)
        feat = features(a, h)
        x, y = pos[t].unbind(-1)
        yaw = torch.atan2(R[t, :, 1, 0], R[t, :, 0, 0])
        dx = front - x
        dy = torch.where(dx > -0.625, direction * 0.516, goal[:, 1]) - y
        vx = ((goal[:, 0] + 0.045 - x) * 1.8).clamp(-0.09, 0.425)
        vx = torch.where(
            (dx > 0) & (dy.abs() > 0.085),
            torch.minimum(vx, ((dx - 0.545) * 0.5).clamp(-0.16, 0.425)),
            vx,
        )
        vx = torch.where(dx < -0.6, vx.clamp_max(0.17), vx)
        vy = (1.92 * dy).clamp(-0.247, 0.247)
        v = rot(torch.stack((vx, vy), 1), -yaw)
        action = torch.cat([v, (-1.8 * yaw[:, None]).clamp(-0.51, 0.51)], 1)
        label = (action / T([0.66, 0.27, 0.765])).clamp(-0.95, 0.95).atanh()
        label = torch.where(openlane[:, None], label, 0.0)
        active = live[t] & ((t < 35) | (t % 3 == 0))
        ret.append(
            torch.cat(
                [feat, obs[t], z.flatten(1), label, openlane.float()[:, None]], 1
            )[active].half()
        )
    print(folder, len(ids), int(openlane.sum()), flush=True)
    return torch.cat(ret)


def update():
    source, name = sys.argv[1:3]
    configure(552641)
    net = Student().cuda()
    net.load_state_dict(torch.load(root / (source + ".pt"), weights_only=True))
    enc = Encoder()
    a = Actor()
    old = copy.deepcopy(net).eval()
    bank = batches(torch.load(root / "dset.pt", weights_only=True, map_location=D))
    fixed = torch.cat([build(a, enc, folder) for folder in sys.argv[3:]])
    free, blocked = [fixed[fixed[:, -1] == k] for k in [1, 0]]
    opt = torch.optim.AdamW(net.parameters(), lr=0.000072, weight_decay=0.0001)
    for it in range(1300):
        z = draw(bank, (218, 275, 275, 124, 18, 0))
        with torch.no_grad():
            prior = old(z[:, :512], z[:, 512:-4])
        z[:, -4:-1] = prior * 0.8 + z[:, -4:-1] * 0.2
        w = torch.cat([sample(free, 95), sample(blocked, 123)]).float()
        w[:, 528:-4] += torch.randn_like(w[:, 528:-4]) * 0.005
        q = loss(net, w)
        L = loss(net, z) + 0.28 * q
        opt.zero_grad()
        L.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 0.5)
        opt.step()
        if it % 250 == 0:
            print(it, float(q), float(L), flush=True)
        if it in [499, 1299]:
            dump(net, name + str(it + 1))


if __name__ == "__main__":
    update()
