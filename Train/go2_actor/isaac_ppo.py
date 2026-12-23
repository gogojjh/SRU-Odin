"""Short PPO refinement in Isaac Sim with the frozen locomotion policy in the loop.

usage: isaac_ppo.py SOURCE.pt CASES.json TAG ITERATIONS SEED
Only the critic and reward use privileged geometry. The actor input is unchanged.
"""

import copy
import json
import sys
import time
import traceback
from pathlib import Path

SIGMA, GAMMA, LAM = 0.13, 0.99, 0.95


def rewards(out, cases):
    import torch
    import torch.nn.functional as F

    live, V = out["live"], out["value"]
    hit = out["force"] > 1.0
    r = 0.35 * (V[:-1] - V[1:]).clamp(-1.5, 1.5)
    # Waiting must cost more than trying a detour, except on closed layouts.
    r = r - torch.where(out["open"], 0.05, 0.02)
    r = r - 0.45 * F.relu(0.10 - out["clear"][1:]) / 0.10
    kick = torch.tensor([bool(c.get("kick")) for c in cases], device="cuda")
    r = r - hit[1:].float() * torch.where(kick, 0.6, 9.0)
    speed = out["state"][1:, :, :2].norm(dim=2)
    r = r - 0.4 * speed * ((~out["open"]) & (V[1:] < 0.4))
    ends = live[:-1] & ~live[1:]
    r = r + ends * (5.0 * out["arrived"] - 7.0 * out["fall"])
    return r * live[:-1]


def main(source, scenes, tag, iterations, seed):
    import torch
    from physics_fix import patch

    patch()
    from hillrig import Rig
    from torch import nn

    from frozen import Actor, Encoder
    from isaac_rollout import episode, summarize
    from disturb import Movers, Walkers, static_walls
    from locomotion_teacher import GRID, Teacher
    from student import Student, dump, root

    cases = json.loads(Path(scenes).read_text())
    with torch.no_grad():
        teacher = Teacher(static_walls(cases), **GRID)
        rig, core, enc = Rig(len(cases), cases), Actor(), Encoder()
        rig.movers = Movers(rig, Walkers(cases))
    torch.manual_seed(seed)
    net = Student().cuda()
    net.load_state_dict(torch.load(source, weights_only=True), strict=True)
    anchor = copy.deepcopy(net).eval()
    bank = torch.load(root / "dset.pt", weights_only=True, map_location="cuda")
    old = [bank[bank[:, -1] == g] for g in (0, 1, 2, 4)]
    critic = nn.Sequential(nn.Linear(520, 192), nn.ELU(), nn.Linear(192, 64), nn.ELU(), nn.Linear(64, 1)).cuda()
    warm = Path(source).with_suffix(".critic")
    if warm.exists():
        critic.load_state_dict(torch.load(warm, weights_only=True))
    vo = torch.optim.Adam(critic.parameters(), lr=1e-3)
    opt = torch.optim.Adam(
        [
            {"params": list(net.patch.parameters()) + list(net.context.parameters()), "lr": 1.2e-4},
            {"params": net.actor.parameters(), "lr": 2.4e-5},
        ],
        eps=1e-5,
    )
    fam = torch.tensor([bool(c.get("terrain")) for c in cases], device="cuda").float()
    for ep in range(iterations + 1):
        t0 = time.time()
        with torch.no_grad():
            out = episode(rig, cases, teacher, net.eval(), enc, core, 1.0, 0.0, seed + ep, SIGMA, True)
            r, live = rewards(out, cases), out["live"][:-1]
            T, n = live.shape
            clock = torch.arange(T, device="cuda")[:, None].expand(T, n) / 100.0
            const = lambda q: q.float()[None].expand(T, n)
            priv = torch.stack([out["value"][:-1] / 20, out["clear"][:-1].clamp(-0.1, 1), out["force"][:-1].gt(1).float(), *out["state"][:-1, :, :2].unbind(2), clock, const(out["open"]), const(fam)], 2)
            Z = torch.cat([out["x"][:-1], priv], 2)
            v = critic(Z).squeeze(-1) * live
            adv, last, nxt = torch.zeros_like(v), 0.0, 0.0
            for t in reversed(range(T)):
                last = (r[t] + GAMMA * nxt - v[t] + GAMMA * LAM * last) * live[t]
                adv[t], nxt = last, v[t]
            target = (v + adv)[live]
            ad = adv[live]
            ad = (ad - ad.mean()) / (ad.std() + 1e-6)
            X, O, Q = out["x"][:-1][live], out["o"][:-1][live], Z[live]
            A, M = out["raw"][:-1][live], out["mu"][:-1][live]
        rows = summarize(cases, out)
        rate = {}
        for q in rows:
            g = rate.setdefault(q["family"] + ("" if q["open"] else "_closed"), [0, 0, 0])
            for j, b in enumerate((1, q["arrived"], q["hit"])):
                g[j] += int(b)
        kl = torch.zeros(())
        clean = sum(q["arrived"] and not q["fall"] and (not q["hit"] or c["family"] == "contact") for q, c in zip(rows, cases)) / len(rows)
        for k in range(8 if ep == 0 else 4):
            for j in torch.randperm(len(ad), device="cuda").split(3072):
                vl = nn.functional.smooth_l1_loss(critic(Q[j]).flatten(), target[j])
                vo.zero_grad()
                vl.backward()
                vo.step()
                if ep == 0 or kl > 0.03:
                    continue
                pred = net(X[j], O[j])
                ratio = (((A[j] - M[j]).square() - (A[j] - pred).square()).sum(1) * 0.5 / SIGMA**2).clamp(-10, 10).exp()
                gain = torch.minimum(ratio * ad[j], ratio.clamp(0.85, 1.15) * ad[j]).mean()
                z = torch.cat([b[torch.randint(len(b), (m,), device="cuda")] for b, m in zip(old, (250, 250, 250, 40))]).float()
                with torch.no_grad():
                    keep = anchor(z[:, :512], z[:, 512:-4]).tanh()
                retain = (net(z[:, :512], z[:, 512:-4]).tanh() - keep).square().sum(1).mean()
                loss = -gain + 5.0 * retain
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
            with torch.no_grad():
                kl = (net(X, O) - M).square().sum(1).mean() * 0.5 / SIGMA**2
        print("PPO", ep, "clean %.3f" % clean, "ret %.2f" % float(r.sum(0).mean()), "kl %.4f" % float(kl), "vl %.3f" % float(vl), rate, "%.0fs" % (time.time() - t0), flush=True)
        del out, X, O, Q, Z
        if ep and (ep % 8 == 0 or ep == iterations):
            dump(net, f"{tag}_{ep}")
            torch.save(critic.state_dict(), root / f"{tag}_{ep}.critic")


if __name__ == "__main__":
    argv, sys.argv = sys.argv[1:], sys.argv[:1]
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "width": 320, "height": 240})
    try:
        import torch

        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        main(argv[0], argv[1], argv[2], int(argv[3]), int(argv[4]))
        print("BATCH_DONE", flush=True)
    except BaseException:
        traceback.print_exc()
    finally:
        app.close()
