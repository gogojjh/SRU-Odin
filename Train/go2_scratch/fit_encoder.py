"""Adapt the depth VAE of SRU to Odin1: rendered scenes with our noise plus real robot images.

The encoder sees the noisy image and must restore the clean one, as in the paper. Real images have no clean
version: extra noise is added and the recorded values are the target. A pull towards the old features keeps
the feature scale expected by the policy network.
usage: fit_encoder.py OUT.pth REAL.npz [steps]
"""

import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import encoders
from env import Go2World
from world import World, make_scenes


def gaussian(x: torch.Tensor):
    mean = x.mean(0)
    cov = torch.cov((x - mean).T) + 1e-3 * torch.eye(x.shape[1], device=x.device)
    return mean, torch.linalg.inv(cov)


def distance(x: torch.Tensor, mean: torch.Tensor, inv: torch.Tensor) -> torch.Tensor:
    d = x - mean
    return ((d @ inv) * d).sum(1).sqrt()


def main(out: str, real_file: str, steps: int = 30000) -> None:
    device, zero = "cuda:0", lambda k: (lambda x: torch.zeros(len(x), k, device=x.device))
    torch.manual_seed(0)
    data = np.load(real_file)
    train, held = (torch.tensor(data[k], device=device).float() for k in ("train", "held"))
    e = Go2World(World(make_scenes(4001, 6144)), 2048, zero(2560), zero(3136), 5)
    old = encoders.network(encoders.DEPTH_WEIGHTS).to(device).eval().requires_grad_(False)
    net = encoders.network(encoders.DEPTH_WEIGHTS).to(device).train()
    parts = lambda m, x: m.vae_sampler.conv(m.depth_encoder(x[:, None]))
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-4, steps, pct_start=0.1)
    ids = torch.arange(2048, device=device)

    def images() -> torch.Tensor:
        """Clean renders at random poses of random scenes."""
        e._reset(ids)
        e.yaw = torch.rand(2048, device=device) * 6.283
        side = (torch.rand(2048, 2, device=device) - 0.5) * 1.0
        moved = e.pos + side
        free = ~e.world.hits(e.scene, moved[:, None], e.ground)[:, 0]
        e.pos = torch.where(free[:, None], moved, e.pos)
        e.sway = torch.randn_like(e.sway) * torch.tensor([0.0, 0, 0, 1, 0.03, 0.03], device=device)
        return e.depth(e._pose(), torch.zeros(2048, device=device))

    def restore(x: torch.Tensor, goal: torch.Tensor, step: int):
        h = parts(net, x)
        mu, logvar = net.vae_sampler.mean_layers(h), net.vae_sampler.logvar_layers(h).clamp(-10, 6)
        y = net.decode(mu + torch.randn_like(mu) * (0.5 * logvar).exp())[:, 0]
        seen = goal > 0
        near = 1 / (0.5 + goal)  # obstacles close to the robot matter most
        loss = ((y - goal).abs() * near * seen).sum() / seen.sum()
        kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).mean()
        with torch.no_grad():
            keep = old(x[:, None])
        return loss + 1e-4 * kl + 0.02 * F.smooth_l1_loss(mu, keep), loss

    t = time.time()
    pool = None
    for step in range(steps):
        if step % 8 == 0:
            clean = images()
            pool = clean, e.noise(clean)
        pick = torch.randint(0, 2048, (384,), device=device)
        e.noise.resample(ids[:512])
        r = train[torch.randint(0, len(train), (128,), device=device)]
        flip = torch.rand(128, device=device) < 0.5
        r = torch.where(flip[:, None, None], r.flip(2), r)
        worse = torch.where((torch.rand_like(r) < 0.1 * torch.rand(128, 1, 1, device=device)), 0.0, r)
        x, goal = torch.cat([pool[1][pick], worse]), torch.cat([pool[0][pick], r])
        with torch.autocast("cuda", torch.bfloat16):
            total, loss = restore(x, goal, step)
        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        plan.step()
        if step % 1000 == 0:
            print(step, round(time.time() - t), "s loss", round(float(loss), 4), flush=True)
    net.eval()
    torch.save(net.state_dict(), out)
    test = torch.cat([images() for _ in range(4)])
    noisy = torch.cat([e.noise(test[k : k + 2048]) for k in range(0, 8192, 2048)])
    for name, m in (("old", old), ("new", net)):
        with torch.no_grad():
            f = lambda x: torch.cat([m(q[:, None]).mean((2, 3)) for q in x.split(512)])
            a, b, c = f(noisy[:4096]), f(noisy[4096:]), f(held)
            mean, inv = gaussian(a)
            db, dc = distance(b, mean, inv), distance(c, mean, inv)
            y = torch.cat([m.decode(m(q[:, None]))[:, 0] for q in noisy.split(512)])
            close = (test > 0) & (test < 2.5)
            err = (y - test).abs()
            yr = torch.cat([m.decode(m(q[:, None]))[:, 0] for q in held.split(512)])
        print(name, "feature distance: rendered median %.2f p95 %.2f | real median %.2f p95 %.2f, real inside p95 of rendered %.3f" % (db.median(), db.quantile(0.95), dc.median(), dc.quantile(0.95), (dc < db.quantile(0.95)).float().mean()), "| restore error below 2.5 m: rendered %.3f m real %.3f m, all %.3f m" % (err[close].mean(), (yr - held).abs()[(held > 0) & (held < 2.5)].mean(), err[test > 0].mean()), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:]))
