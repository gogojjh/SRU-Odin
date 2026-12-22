import torch
import torch.nn.functional as F
from torch import nn

from cases import closed, make
from frozen import Actor, Encoder
from sim import D, T, clearance, command, obs, rot, scene, start
from student import Student, batches, configure, draw, dump, features, loss, root


def metrics(cases, res):
    return " ".join(
        f"{g}:{int(c[:, 0].sum())}/{int(c[:, 1].sum())}"
        + (f"/{c[:, 2].mean():.1f}deg" if g == "open" else "")
        for g in dict.fromkeys(q["kind"] for q in cases)
        for c in [res[[q["kind"] == g for q in cases]]]
    )


@torch.no_grad()
def simulate(a, enc, net, cases, sigma):
    sc = scene(cases)
    n = len(cases)
    p, y, v, last, cmd, h, c = start(n)
    live = torch.ones_like(y, dtype=torch.bool)
    ever = ~live
    stop = T([x["kind"] == "deadend" for x in cases]).bool()
    gap = sc.d
    total = y
    stall = y
    touch = y
    near = y + 2
    history = []
    gain = 0.83 + torch.rand(n, 3, device=D) * 0.29
    for t in range(78):
        xyz, R = sc.pose(p, y)
        img = sc.depth(xyz, R, t)
        s = obs(v, last, p, y, sc.goal)
        if sigma:
            s[:, :8] += torch.randn_like(s[:, :8]) * T(
                [0.055, 0.045, 0.03, 0.06, 0.06, 0.06, 0.026, 0.024]
            )
            img = img.masked_fill(torch.rand_like(img) < 0.009, 0.0)
        em = enc(img)
        _, h, c, _ = a(s, a.visual(em), h, c)
        x = features(a, h)
        o = torch.cat((s, em.flatten(1)), 1)
        mu = net(x, o)
        raw = mu + torch.randn_like(mu) * sigma
        last = raw
        cmd = 0.5 * cmd + 0.5 * command(raw)
        v = (v * 0.17 + cmd * 0.83 * gain) * live[:, None]
        candidate = p + 0.2 * rot(v[:, :2], y)
        yaw = y + 0.2 * v[:, 2]
        xyz, R = sc.pose(candidate, yaw)
        cl = clearance(sc, xyz, R)
        collision = (cl < 0.025) & live
        # Contact in the training surrogate arrests motion, leaving a chance to reverse.
        p = torch.where(collision[:, None], p, candidate)
        v = torch.where(collision[:, None], 0.0, v)
        y = torch.where(collision, y, yaw)
        prev = gap
        gap = (sc.goal - p).norm(dim=1)
        stall = torch.where(v[:, :2].norm(dim=1) < 0.075, stall + 1, 0.0)
        arrived = (gap < 0.25) & live & ~collision
        lifted = ever & (near < 0.095) & (cl > 0.095) & live
        hitcost = collision.float() * torch.where(ever, 1.8, 11.0)
        danger = F.relu(0.16 - cl)
        speed = cmd[:, :2].norm(dim=1)
        r = (
            8 * (prev - gap)
            - 0.04
            - 1.65 * danger
            - 0.15 * (stall >= 8).float()
            + 13.0 * arrived.float()
            + 1.8 * lifted.float()
            - 0.018 * cmd[:, 2].square()
        )
        r = torch.where(stop, -0.22 * speed - 0.045 * cmd[:, 2].abs() - 0.9 * danger, r)
        r = (r - hitcost - 2.5 * danger * speed) * live
        near = cl
        total = total + r
        touch = touch + collision.float()
        ever = ever | collision
        history.append((x, o, mu, raw, r, live))
        live = live & ~arrived & (touch < 10)
        if not live.any():
            break
    ok = torch.where(stop, ~ever & (speed < 0.1), ~ever & (gap < 0.25))
    return [torch.stack(col) for col in zip(*history)], torch.stack(
        [ok, ever, y.abs().rad2deg(), total], 1
    ).cpu().numpy()


def go():
    configure(76715)
    net = Student().cuda()
    net.load_state_dict(torch.load(root / "student2600.pt", weights_only=True))
    enc = Encoder()
    a = Actor()
    bank = batches(torch.load(root / "dset.pt", weights_only=True, map_location=D))
    critic = nn.Sequential(
        nn.Linear(512, 160), nn.ELU(), nn.Linear(160, 64), nn.ELU(), nn.Linear(64, 1)
    ).cuda()
    vo = torch.optim.Adam(critic.parameters(), lr=0.0012)
    opt = torch.optim.Adam(net.parameters(), lr=0.000012, eps=1e-5)
    dev = list(
        make(930111, 14, ["open", "low", "chicane", "door", "turn", "passage"])
    ) + list(closed(87063, 12))
    best = -1e5
    for ep in range(37):
        sigma = 0.16 - ep * 0.001
        cs = list(
            make(
                827315 + ep,
                16,
                ["low", "chicane", "door", "chicane", "open", "turn", "passage", "low"],
            )
        ) + list(closed(81421 + ep, 18))
        (x, o, mu, u, r, live), score = simulate(a, enc, net, cs, sigma)
        with torch.no_grad():
            v = critic(x).squeeze(-1) * live
            adv = torch.zeros_like(v)
            last = 0.0
            nxt = 0.0
            for t in reversed(range(len(x))):
                last = ((r[t] + 0.988 * nxt - v[t]) + 0.988 * 0.954 * last) * live[t]
                adv[t] = last
                nxt = v[t]
            target = (v + adv)[live]
            ad = adv[live]
            ad = (ad - ad.mean()) / (ad.std() + 1.0e-6)
            X = x[live]
            O = o[live]
            old = mu[live]
            actions = u[live]
        for _ in range(4):
            for j in torch.randperm(len(ad), device=D).split(1536):
                vl = F.smooth_l1_loss(critic(X[j]).flatten(), target[j])
                vo.zero_grad()
                vl.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                vo.step()
                if not ep:
                    continue
                pred = net(X[j], O[j])
                logratio = (
                    (old[j] - actions[j]).square() - (pred - actions[j]).square()
                ).sum(1) * (0.5 / sigma**2)
                ratio = logratio.clamp(-12.0, 12.0).exp()
                surrogate = torch.minimum(
                    ratio * ad[j], ratio.clamp(0.85, 1.15) * ad[j]
                )
                L = -surrogate.mean() + 1.5 * loss(net, draw(bank))
                opt.zero_grad()
                L.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.6)
                opt.step()
            with torch.no_grad():
                kl = (net(X, O) - old).square().sum(1).mean() * (0.5 / sigma**2)
            if kl > 0.024:
                break
        if ep % 4 == 0:
            _, val = simulate(a, enc, net, dev, 0.0)
            quality = val[:, 0].sum() - val[:, 1].sum() - val[:28, 2].mean()
            print(
                ep,
                round(float(kl), 4),
                round(score[:, 3].mean(), 2),
                metrics(dev, val),
                quality,
                flush=True,
            )
            if ep and quality > best:
                best = quality
                name = "learn" + str(ep)
                dump(net, name)
    print("SELECTED", name, flush=True)


if __name__ == "__main__":
    go()
