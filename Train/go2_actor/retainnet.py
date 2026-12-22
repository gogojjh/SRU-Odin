import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from frozen import Actor, Encoder
from onpolicy import build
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
def sidefix(a, enc, f):
    z = np.load(locate(f) + ".npz")
    cs = json.loads((Path(locate(f)).parent / "cases.json").read_text())
    ids = [i for i, q in enumerate(cs) if q.get("profile") == "side"]
    s = T(z["state"][:, ids])
    depth = T(z["depth"][:, ids]) * 0.001
    live = T(z["active"][:, ids]).bool()
    pos = T(z["pos"][: len(s), ids, :2])
    R = T(z["rot"][: len(s), ids])
    goal = T(z["goal"][ids, :2])
    h = c = torch.zeros(len(ids), 512, device=D)
    rows = []
    for t in range(len(live) - 1):
        if not live[t].any():
            break
        emb = enc(depth[t])
        _, h, c, _ = a(s[t], a.visual(emb), h, c)
        yaw = torch.atan2(R[t, :, 1, 0], R[t, :, 0, 0])
        dif = goal - pos[t]
        xy = rot(
            torch.stack(
                [
                    (dif[:, 0] * 1.35).clamp(0, 0.49),
                    (dif[:, 1] * 1.05).clamp(-0.21, 0.21),
                ],
                1,
            ),
            -yaw,
        )
        target = torch.cat([xy, (-1.5 * yaw).clamp(-0.53, 0.53)[:, None]], 1)
        u = (target / T([0.66, 0.27, 0.765])).clamp(-0.91, 0.91).atanh()
        rows.append(
            torch.cat([features(a, h), s[t], emb.flatten(1), u, live[t][:, None]], 1)[
                live[t]
            ].half()
        )
    return torch.cat(rows)


def adjust():
    configure(8352)
    net = Student().cuda()
    net.load_state_dict(torch.load(root / "navi6.pt", weights_only=True))
    anchor = copy.deepcopy(net).eval()
    old = Student().cuda().eval()
    old.load_state_dict(torch.load(root / "learn36.pt", weights_only=True))
    a = Actor()
    enc = Encoder()
    side = torch.cat([sidefix(a, enc, f) for f in ["nhill", "ppohill", "lessonsH"]])
    obstacles = torch.cat(
        [build(a, enc, f) for f in ["nhill", "up2", "lessonsH", "ppohill"]]
    )
    bank = batches(torch.load(root / "dset.pt", weights_only=True, map_location=D))
    opt = torch.optim.AdamW(net.parameters(), lr=0.000046, weight_decay=0.0001)
    for it in range(980):
        z = draw(bank, (250, 270, 221, 100, 25, 65))
        with torch.no_grad():
            flat = (z[:, -1] == 0) | (z[:, -1] == 1)
            p = old(z[:, :512], z[:, 512:-4])
            q = anchor(z[:, :512], z[:, 512:-4])
            z[:, -4:-1] = torch.where(
                flat[:, None], 0.92 * p + 0.08 * q, 0.8 * q + 0.2 * z[:, -4:-1]
            )
        v = sample(obstacles, 180).float()
        with torch.no_grad():
            v[:, -4:-1] = 0.74 * anchor(v[:, :512], v[:, 512:-4]) + 0.26 * v[:, -4:-1]
        l = (
            loss(net, z)
            + 0.35 * loss(net, v)
            + 0.105 * loss(net, sample(side, 120).float())
        )
        opt.zero_grad()
        l.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 0.42)
        opt.step()
        if it % 240 == 0:
            print(it, float(l), flush=True)
        if it in (379, 979):
            dump(net, "steady" + str(it + 1))


if __name__ == "__main__":
    adjust()
