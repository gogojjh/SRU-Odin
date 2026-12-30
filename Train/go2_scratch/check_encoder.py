"""Distance between real and rendered images in feature space, for recordings with the present camera mount."""

import sys

import numpy as np
import torch

import encoders
from env import Go2World
from fit_encoder import distance, gaussian
from world import World, make_scenes


def main(replay: str, *weights: str) -> None:
    device, zero = "cuda:0", lambda k: (lambda x: torch.zeros(len(x), k, device=x.device))
    data = np.load(replay)
    e = Go2World(World(make_scenes(8100, 6144)), 2048, zero(2560), zero(3136), 7)
    sim = []
    for _ in range(6):
        e._reset(torch.arange(2048, device=device))
        sim.append(e.noise(e.depth(e._pose(), torch.zeros(2048, device=device))))
    sim = torch.cat(sim)
    recs = list(dict.fromkeys(k.split("/")[0] for k in data.files))
    for name in ("old", *weights):
        net = encoders.network(encoders.DEPTH_WEIGHTS if name == "old" else name).to(device).eval()
        f = lambda x: torch.cat([net(q[:, None]).mean((2, 3)) for q in x.split(512)])
        a = f(sim[:8192])
        mean, inv = gaussian(a)
        limit = distance(f(sim[8192:]), mean, inv).quantile(0.95)
        line = []
        for kind in ("linear", "pooled"):
            for r in recs:
                x = torch.tensor(data[f"{r}/{kind}"].astype(np.float32), device=device)
                d = distance(f(x), mean, inv)
                line.append("%s %s median %.2f inside %.2f" % (kind, r[-12:], d.median(), (d < limit).float().mean()))
        print(name[-14:], "limit %.2f |" % limit, " | ".join(line), flush=True)


if __name__ == "__main__":
    with torch.no_grad():
        main(*sys.argv[1:])
