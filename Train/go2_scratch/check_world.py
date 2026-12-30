"""Compare the warp world with the analytic scenes of the exam: depth images, floor height and footprint contact."""

import numpy as np
import torch

import scenes
import sensor
from env import attitude
from scenes import MAKERS, mesh, pairs, rasterise
from sim import HillScene, clearance
from world import World

rng, cases, rows = np.random.default_rng(5), [], []
while len(cases) < 160:
    name = ("blocks", "platforms", "descents", "halls", "rooms")[len(cases) % 5]
    c = MAKERS[name](rng)
    if not c.pop("ok", True):
        continue
    c["ceiling"] = 30.0
    z, top, flags = rasterise(c)
    p, clear = pairs(rng, c, z, flags)
    if len(p):
        cases.append(c)
        rows.append(dict(kind=0, room=c["room"], pairs=p, route=scenes.routes(z, clear, p), movers=np.zeros((2, 11), np.float32), tri=mesh(rng, c), z=z, top=top, flags=flags))
w, ref = World(rows), HillScene(cases, 2, "real")
n, s = len(cases), torch.arange(len(cases), device="cuda:0")
row = w.pairs[s, 1]
yaw = row[:, 6]
R = attitude(yaw, torch.full_like(yaw, 0.05), torch.full_like(yaw, -0.03))
trunk = torch.cat([row[:, :2], row[:, 2:3] + 0.302], 1)
origin = trunk + (R * ref.offset).sum(-1)
rays = ref.rays @ R.transpose(1, 2)
a, b = w.cast(s, origin, rays, 40.0), ref.raycast(origin[:, None], rays)
down = (rays[..., 2] < 0.02) & (b < 10)  # the ceilings differ on purpose
err = (a - b).abs()[down]
print("rays", int(down.sum()), "median error m", float(err.median()), "share above 2 cm", float((err > 0.02).float().mean()))
print("offset", ref.offset.tolist(), sensor.MOUNT_P)
flat = [i for i, c in enumerate(cases) if not c.get("terrain")]
f = torch.tensor(flat, device="cuda:0")
K = 3000
P = torch.stack([torch.rand(n, K, device="cuda:0") * 7 - 1, torch.rand(n, K, device="cuda:0") * 6 - 3], -1)
near = w.hits(s, P, torch.zeros(n, device="cuda:0"))
solid = lambda m: torch.stack([((P >= q[:, None, 0, :2] - m) & (P <= q[:, None, 1, :2] + m)).all(-1) & (q[:, None, 0, 2] < 0.8) for q in ref.boxes]).any(0)
sure, maybe = solid(0.0)[f], solid(0.055)[f]
print("solid points", int(sure.sum()), "missed", int((sure & ~near[f]).sum()), "| free points", int((~maybe).sum()), "false alarms", int((~maybe & near[f]).sum()))
