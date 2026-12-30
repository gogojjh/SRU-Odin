"""Open-loop replay of real recordings: does a policy want to walk when the way ahead is clear?

A goal is held 5 m straight ahead (and, mirrored, the images are flipped) while the recorded depth and
odometry are fed in. Reported per policy: share of clear frames with a forward command below 0.3 m/s, mean
command, sideways and turning bias, and the difference between a recording and its mirror image.
usage: replay.py REPLAY.npz [NAME=policy.onnx|checkpoint.pt[:encoder.pth[:pooled|linear]] ...]
"""

import math
import sys

import numpy as np
import torch

import encoders
from env import LIMIT
from exam import policy

GO2 = lambda top: lambda r: torch.stack([torch.where(r[:, 0].tanh() > 0, (r[:, 0].tanh() * 1.1).clamp(max=1), r[:, 0].tanh()) * top, 0.27 * r[:, 1].tanh(), 0.765 * r[:, 2].tanh()], 1)


def loader(spec: str):
    """Return act(state16, image, h, c), command(raw) and which image the policy is fed on the robot."""
    path, _, extra = spec.partition(":")
    if path.endswith(".onnx"):
        from frozen import Encoder, session

        net, enc = session(path), Encoder()
        top = 1.5 if "v3" in path or "v4" in path else 0.8

        def act(state, img, h, c):
            obs = torch.cat([state, enc(img[:, None]).flatten(1)], 1)
            raw, h, c = net.run(None, dict(obs=obs.cpu().numpy(), h_in=h[None].cpu().numpy(), c_in=c[None].cpu().numpy()))
            return tuple(torch.as_tensor(q, device="cuda") for q in (raw, h[0], c[0]))

        return act, GO2(top), "flat" if top == 1.5 else "linear"
    weights, _, image = extra.partition(":")
    enc, net = encoders.frozen(weights or encoders.DEPTH_WEIGHTS, "cuda", (40, 64)), policy(path, None)
    act = lambda state, img, h, c: net(torch.cat([state, enc(img)], 1), h, c)
    return act, lambda r: r.tanh() * torch.tensor(LIMIT, device="cuda"), image or "pooled"


def run(name: str, spec: str, data) -> dict:
    act, command, kind = loader(spec)
    slow, count, cmds, diffs = 0, 0, [], []
    detail = {}
    for rec in dict.fromkeys(k.split("/")[0] for k in data.files):
        img = torch.tensor(data[rec + "/" + kind].astype(np.float32), device="cuda")
        state, clear, t = data[rec + "/state"].astype(np.float32), data[rec + "/clear"], data[rec + "/t"]
        h = c = torch.zeros(2, 512, device="cuda")
        last, out = torch.zeros(2, 3, device="cuda"), []
        flip = torch.tensor([1, -1, 1, -1, 1, -1, 1, -1, 1.0], device="cuda")
        goal = torch.tensor([1.0, 0, 0, math.log1p(5.0)], device="cuda")
        for k in range(len(t)):
            s = torch.tensor(state[k], device="cuda")
            s = torch.stack([s, s * flip])
            x = torch.stack([img[k], img[k].flip(1)])
            raw, h, c = act(torch.cat([s, last, goal.expand(2, 4)], 1), x, h, c)
            last = raw
            out.append(command(raw))
        out = torch.stack(out).cpu().numpy()  # time, original or mirrored, command
        ok = clear.astype(bool) & (np.arange(len(t)) > 5)
        slow += (out[ok, 0, 0] < 0.3).sum() + (out[ok, 1, 0] < 0.3).sum()
        count += 2 * ok.sum()
        cmds.append(out[ok, 0])
        diffs.append(np.abs(out[ok, 0] * [1, -1, -1] - out[ok, 1]))
        detail[rec] = round(float((out[ok, :, 0] < 0.3).mean()), 3) if ok.any() else None
    c, d = np.concatenate(cmds), np.concatenate(diffs)
    print("%-10s idle when clear %5.1f%% of %d | mean vx %.2f vy %+.3f wz %+.3f | mirror difference on clear frames vx %.3f vy %.3f wz %.3f |" % (name, 100 * slow / count, count, *c.mean(0), *d.mean(0)), detail, flush=True)


if __name__ == "__main__":
    data = np.load(sys.argv[1])
    with torch.no_grad():
        for a in sys.argv[2:]:
            run(*a.split("=", 1), data)
