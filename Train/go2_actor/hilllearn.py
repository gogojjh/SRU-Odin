import copy

import torch
from torch import nn

from frozen import Actor, Encoder
from landscape import terrain_set
from onpolicy import build
from sim import D, HillScene, T, command, obs, rot, start
from student import (
    Student,
    batches,
    configure,
    draw,
    dump,
    features,
    loss,
    root,
    sample,
)


@torch.no_grad()
def livehill(net, a, enc, seed):
    cs = list(terrain_set(seed, 320, "clutter"))
    n = len(cs)
    sc = HillScene(cs, steps=40, profile="real")
    p, y, v, last, cmd, h, c = start(n)
    p[:, 0] -= 0.035
    front = T([b["boxes"][-1][0][0] for b in cs])
    free = (T([b["terrain"]["width"] for b in cs]) > 1.58) & (
        sc.goal[:, 0] - front > 0.68
    )
    side = T([-b["sign"] for b in cs])
    gz = T([b["goal_z"] for b in cs])
    stop = T([b["terrain"]["start"] for b in cs]) - 0.18
    p[:, 1] += torch.randn_like(y) * 0.027
    y += torch.randn_like(y) * 0.033
    ret = []
    for t in range(25):
        xyz, R = sc.pose(p, y)
        xyz[:, 2] += 0.017 + torch.randn_like(y) * 0.006
        depth = sc.depth(xyz, R, t)
        emb = enc(depth)
        s = obs(v, last, p, y, sc.goal)
        rel = torch.cat([rot(sc.goal - p, -y), gz[:, None]], 1)
        norm = rel.norm(dim=1, keepdim=True).clamp_min(0.001)
        s[:, 12:15] = rel / norm
        s[:, 15:] = norm.log1p()
        s[:, :8] += torch.randn_like(s[:, :8]) * T(
            [0.025, 0.024, 0.034, 0.07, 0.06, 0.06, 0.033, 0.025]
        )
        _, h, c, _ = a(s, a.visual(emb), h, c)
        x = features(a, h)
        o = torch.cat([s, emb.flatten(1)], 1)
        mu = net(x, o)
        dy = side * 0.512 - p[:, 1]
        vx = torch.minimum(
            torch.full_like(y, 0.42), ((front - p[:, 0] - 0.54) * 0.5).clamp_min(0.0)
        )
        vgoal = rot(torch.stack([vx, (dy * 1.8).clamp(-0.24, 0.24)], 1), -y)
        goal = torch.cat([vgoal, (-1.7 * y[:, None]).clamp(-0.42, 0.42)], 1)
        target = (goal / T([0.66, 0.27, 0.765])).clamp(-0.96, 0.96).atanh()
        target = torch.where(free[:, None], target, 0.0)
        ret.append(torch.cat([x, o, target, free[:, None]], 1)[p[:, 0] < stop].half())
        last = mu * 0.76 + target * 0.24 + torch.randn_like(mu) * 0.05
        cmd = 0.5 * cmd + 0.5 * command(last)
        v = 0.17 * v + 0.83 * cmd
        p = p + 0.2 * rot(v[:, :2], y)
        y = y + 0.2 * v[:, 2]
    return torch.cat(ret)


def iterate():
    configure(84495)
    net = Student().cuda()
    net.load_state_dict(torch.load(root / "pupil1300.pt", weights_only=True))
    enc = Encoder()
    a = Actor()
    old = copy.deepcopy(net).eval()
    bank = batches(torch.load(root / "dset.pt", weights_only=True, map_location=D))
    on = torch.cat(
        [build(a, enc, s) for s in ("up2", "lessonsH", "puphill", "ppohill")]
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.000072, weight_decay=0.0001)
    aug = []
    for ep in range(7):
        aug.append(livehill(net, a, enc, 44313 + ep))
        pool = torch.cat(aug)
        for i in range(240):
            z = draw(bank, (200, 240, 310, 115, 20, 20))
            with torch.no_grad():
                prior = old(z[:, :512], z[:, 512:-4])
            z[:, -4:-1] = prior * 0.84 + z[:, -4:-1] * 0.16
            w = sample(pool, 200).float()
            q = loss(net, w)
            L = loss(net, z) + 0.24 * q + 0.21 * loss(net, sample(on, 160).float())
            opt.zero_grad()
            L.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
        print(ep, len(pool), float(q), float(L), flush=True)
        if ep in [2, 6]:
            dump(net, "navi" + str(ep))


if __name__ == "__main__":
    iterate()
