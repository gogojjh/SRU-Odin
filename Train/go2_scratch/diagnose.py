"""Where does a policy fail in the fast world? One episode per environment, deterministic actions.

usage: diagnose.py CHECKPOINT.pt ENCODER.pth|old [kind,kind]
"""

import sys

import numpy as np
import torch

import encoders
from env import KINDS, Go2World
from exam import policy
from world import World, make_scenes

N = 2048


def main(path: str, encoder: str, only: str = "") -> None:
    import scenes

    device = "cuda:0"
    rows = make_scenes(9001, 6000)
    if only:
        rows = [r for r in rows if KINDS[r["kind"]] in only.split(",")]
    w = World(rows, device)
    e = Go2World(w, N, encoders.frozen(encoders.DEPTH_WEIGHTS if encoder == "old" else encoder, device, (40, 64)), lambda x: torch.zeros(len(x), 3136, device=device), 11)
    act = policy(path, None)
    kind, start, goal, level = w.kind[e.scene].clone(), e.pos.clone(), e.goal.clone(), e.ground.clone()
    out = torch.zeros(N, dtype=torch.long, device=device)  # 1 reached, 2 hit hard, 3 stuck in contact, 4 fell, 5 time
    end, far = torch.zeros(N, 2, device=device), torch.zeros(N, device=device)
    touched, h, live = torch.zeros(N, device=device), torch.zeros(N, 512, device=device), torch.ones(N, dtype=torch.bool, device=device)
    e.par["freeze_at"][:] = 1e6
    reset = e._reset
    e._reset = lambda ids: None  # keep finished robots where they are; only the first ending counts
    obs = e._observe()["policy"]
    z_end = torch.zeros(N, device=device)
    for _ in range(300):
        raw, h, _ = act(torch.cat([obs[:, :16], obs[:, 19:]], 1), h, h)
        obs, _, done, _ = e.step(raw)
        touched = torch.maximum(touched, (e.impact > 0).float() * live)
        new = live & (done > 0)
        code = torch.where(e.success, 1, torch.where(e.fell, 4, torch.where(e.impact > 0.75, 2, torch.where(e.touching > 1.5, 3, 5))))
        out, end, z_end = torch.where(new, code, out), torch.where(new[:, None], e.pos, end), torch.where(new, e.ground, z_end)
        live &= ~new
    names = ["none", "reached", "hard hit", "stuck", "fell", "time"]
    for k in range(len(KINDS)):
        m = kind == k
        if m.sum():
            print("%-11s n=%4d" % (KINDS[k], m.sum()), {names[c]: round(float((out[m] == c).float().mean()), 3) for c in range(6) if (out[m] == c).any()}, "touched but reached %.3f" % float(((out == 1) & (touched > 0))[m].float().mean()))
    up = goal[:, 2] - level
    for name, m in (("up", up > 0.05), ("down", up < -0.05)):
        t = m & ((kind == KINDS.index("platforms")) | (kind == KINDS.index("descents")))
        for label, q in (("start in front of the stairs", (start[:, 0] < 1.5) & (start[:, 1].abs() < 0.8)), ("start elsewhere", ~((start[:, 0] < 1.5) & (start[:, 1].abs() < 0.8)))):
            s = t & q
            if s.sum():
                print(name, label, int(s.sum()), {names[c]: round(float((out[s] == c).float().mean()), 3) for c in range(1, 6)}, "failed at goal level %.2f" % float(((z_end - goal[:, 2]).abs() < 0.05)[s & (out != 1)].float().mean()))


if __name__ == "__main__":
    with torch.no_grad():
        main(*sys.argv[1:])
