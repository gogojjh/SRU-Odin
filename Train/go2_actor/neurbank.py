import json
import sys
from pathlib import Path

import numpy as np
import torch

from frozen import Actor, Encoder
from sim import D, T
from student import configure, features, locate, root


@torch.no_grad()
def collect(folder, a, enc):
    z = np.load(locate(folder) + ".npz")
    cases = json.loads((Path(locate(folder)).parent / "cases.json").read_text())
    state = T(z["state"])
    live = T(z["active"]).bool()
    raw = T(z["raw"])
    depth = T(z["depth"]) * 0.001
    cmd = T(z["cmd"])
    m = z["metrics"]
    post = z["after_stop"]
    hill = "climb" in z
    mode = torch.zeros_like(live, dtype=torch.long)
    if "mode" in z:
        mode[:-1] = T(z["mode"]).long()
    success = (
        (m[:, 1] > 0)
        & (m[:, 2] == 0)
        & (m[:, 13] == 0)
        & (post[:, 0] <= 0.25)
        & (post[:, 5] <= 0.10)
        & (post[:, 3] <= 1)
    )
    if hill:
        success = z["climb"][:, 0] > 0
    dead = np.array([c["kind"] == "deadend" for c in cases])
    clutter = np.array([c.get("profile") == "clutter" for c in cases])
    stop = (clutter | dead) & (m[:, 15] <= 1) & (m[:, 1] < 1) & (m[:, 11] < 0.5)
    recover = (
        (m[:, 2] > 0)
        & (m[:, 1] > 0)
        & (post[:, 0] <= 0.25)
        & (post[:, 5] <= 0.10)
        & (m[:, 13] == 0)
    )
    keep = success | stop
    if folder == "post4":
        keep = recover
    if folder.startswith("trap"):
        keep = keep & ~dead | stop
    if not keep.any():
        return []
    # Map demonstrated velocity back through the simulator's fixed low-pass and tanh.
    target = raw.clone()
    target[1:] = raw[1:]
    if "mode" in z:
        prev = torch.cat([torch.zeros_like(cmd[:1]), cmd[:-1]])
        direct = (
            ((2 * cmd - prev) / T([0.66, 0.27, 0.765])).clamp(-0.965, 0.965).atanh()
        )
        target = torch.where((mode > 0)[:, :, None], direct, raw)
    target = target.clamp(-4, 4)
    # Reconstruct memory with the student's own action convention.
    state[1:, :, 9:12] = target[:-1]
    hh = cc = torch.zeros((len(cases), 512), device=D)
    keep = T(keep).bool()
    stop = T(stop).bool()
    cat = T(
        [
            3
            if c.get("profile") == "clutter"
            else 2
            if hill
            else 5
            if c["kind"] == "deadend"
            else 1
            if c["kind"] in ["low", "chicane", "offset", "uTurn"]
            else 0
            for c in cases
        ]
    ).long()
    ret = []
    for t in range(len(live) - 1):
        use = keep & live[t]
        if not use.any():
            break
        emb = enc(depth[t])
        _, hh, cc, _ = a(state[t], a.visual(emb), hh, cc)
        x = features(a, hh)
        tag = torch.where((mode[t] >= 1) & (mode[t] <= 3), 4, cat)
        tag = torch.where(stop, 5, tag)
        if folder == "post4":
            use = use & ((mode[: t + 1] > 0).any(0))
        if t > 6:
            use = use & (~stop | (t % 13 == 0))
        if use.any():
            ret.append(
                torch.cat([x, state[t], emb.flatten(1), target[t], tag[:, None]], 1)[
                    use
                ].half()
            )
    print(folder, len(cases), int(keep.sum()), sum(len(v) for v in ret), flush=True)
    return ret


if __name__ == "__main__":
    configure(518071)
    a = Actor()
    enc = Encoder()
    parts = []
    for folder in sys.argv[2:]:
        parts += collect(folder, a, enc)
    x = torch.cat(parts)
    print(x.shape, torch.bincount(x[:, -1].long()), flush=True)
    with open(root / (sys.argv[1] + ".pt"), "xb") as f:
        torch.save(x.cpu(), f)
