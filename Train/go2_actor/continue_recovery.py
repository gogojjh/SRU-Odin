"""Continue the full Recovery actor from Isaac rollouts labelled by the locomotion teacher.

usage: continue_recovery.py SOURCE TAG {A|B} STEPS SEED ROLLOUT_DIR[,DIR...] [--anchor PT]
Arm A trains the depth branch. Arm B also trains the dense actor at a tenth of the rate.
"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch import nn

from frozen import Actor, Encoder
from sim import D
from locomotion_teacher import Teacher, to_raw
from student import Student, configure, dump, features, root

REPLAY = {0: 200, 1: 240, 2: 240, 4: 30}  # motion, avoidance, ascent, recovery


@torch.no_grad()
def load_rollout(folder: Path, core: Actor, enc: Encoder) -> Dict[str, torch.Tensor]:
    """Recompute frozen features. Keep layouts the teacher completed or proved closed."""
    cases = json.loads((folder / "cases.json").read_text())
    proof = json.loads((folder / "fast.json").read_text())
    valid = [
        (p["arrived"] and not p["fall"] and (not p["hit"] or c["family"] == "contact"))
        or (not p["open"] and not p["hit"] and not p["fall"])
        for p, c in zip(proof, cases)
    ]
    kinds = ["landing", "deadend", "contact"]
    kind = torch.tensor([kinds.index(c["family"]) if c["family"] in kinds else 3 for c in cases], device=D)
    valid = torch.tensor(valid, device=D)
    rows: List[torch.Tensor] = []
    teacher = Teacher(cases)
    for path in sorted(folder.glob("*.npz")):
        z = np.load(path)
        state, depth = torch.tensor(z["state"], device=D), torch.tensor(z["depth"], device=D) * 0.001
        live, clear = torch.tensor(z["live"], device=D), torch.tensor(z["clear"], device=D)
        pos, yaw = torch.tensor(z["pos"], device=D), torch.tensor(z["yaw"], device=D)
        h = c = torch.zeros(len(cases), 512, device=D)
        for t in range(len(live)):
            emb = enc(depth[t][:, None])
            _, h, c, _ = core(state[t], core.visual(emb), h, c)
            # Labels depend only on the visited state, so old rollouts follow the current teacher.
            v, _ = teacher.act(pos[t, :, :2], yaw[t], state[t][:, [0, 1, 5]])
            label = to_raw(v)
            use = live[t] & valid
            # Thin long stationary holds.
            use = use & ((label.abs().amax(1) > 0.02) | (t % 5 == 0) | (t < 4))
            if use.any():
                row = torch.cat([features(core, h), state[t], emb.flatten(1), label, kind[:, None]], 1)
                rows.append(row[use].half())
                near = use & (clear[t] < 0.14) & (kind == 0)
                if near.any():
                    row[:, -1] = 4
                    rows.append(row[near].half())
    data = torch.cat(rows)
    print(folder.name, "valid", int(valid.sum()), "/", len(cases), "rows", torch.bincount(data[:, -1].long()).tolist(), flush=True)
    return data


def act_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    w = pred.new_tensor([1.5, 1.0, 1.2])
    err = ((pred.tanh() - target.tanh()).square() * w).mean(1)
    return err + 0.028 * nn.functional.smooth_l1_loss(pred, target, reduction="none").mean(1)


def pick(x: torch.Tensor, n: int) -> torch.Tensor:
    return x[torch.randint(len(x), (n,), device=x.device)].float()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("tag")
    p.add_argument("arm", choices="AB")
    p.add_argument("steps", type=int)
    p.add_argument("seed", type=int)
    p.add_argument("rollouts")
    p.add_argument("--teach", type=float, default=1.0)
    args = p.parse_args()
    configure(args.seed)
    core, enc = Actor(), Encoder()
    anchor = Student().cuda().eval()
    anchor.load_state_dict(torch.load(root / "steady980.pt", weights_only=True), strict=True)
    net = Student().cuda()
    net.load_state_dict(torch.load(args.source, weights_only=True), strict=True)
    if args.arm == "A":
        net.actor.requires_grad_(False)
    bank = torch.load(root / "dset.pt", weights_only=True, map_location=D)
    # Old platform (3) and mixed stop (5) rows teach waiting at the stair foot.
    old = {g: bank[bank[:, -1] == g] for g in REPLAY}
    new = torch.cat([load_rollout(root / f, core, enc) for f in args.rollouts.split(",")])
    groups = [new[new[:, -1] == k] for k in range(5)]
    groups = [g for g in groups if len(g)]
    probe = torch.cat([pick(old[g], 700) for g in (0, 1, 2)])
    with torch.no_grad():
        base = anchor(probe[:, :512], probe[:, 512:-4])
        print("zero update max", float((net(probe[:, :512], probe[:, 512:-4]) - base).abs().max()))
    opt = torch.optim.AdamW(
        [
            {"params": list(net.context.parameters()) + list(net.patch.parameters()), "lr": 7e-4},
            {"params": [q for q in net.actor.parameters() if q.requires_grad], "lr": 7e-5},
        ][: 2 if args.arm == "B" else 1],
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=2e-5)
    share = {5: (270, 100, 120, 100, 170), 4: (300, 130, 150, 120), 3: (330, 170, 200), 2: (400, 300), 1: (700,)}[len(groups)]
    for it in range(args.steps):
        z = torch.cat([pick(old[g], n) for g, n in REPLAY.items()])
        z[:, :512] += torch.randn_like(z[:, :512]) * 0.003
        with torch.no_grad():
            keep = anchor(z[:, :512], z[:, 512:-4])
        w = torch.cat([pick(g, n) for g, n in zip(groups, share)])
        w[:, :512] += torch.randn_like(w[:, :512]) * 0.003
        retain = act_loss(net(z[:, :512], z[:, 512:-4]), keep).mean()
        teach = act_loss(net(w[:, :512], w[:, 512:-4]), w[:, -4:-1])
        loss = 1.6 * retain + args.teach * teach.mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 0.6)
        opt.step()
        sched.step()
        if it % 500 == 0 or it == args.steps - 1:
            with torch.no_grad():
                drift = (net(probe[:, :512], probe[:, 512:-4]).tanh() - base.tanh()).abs().mean(0)
            k = w[:, -1]
            print(it, "retain %.5f" % retain, "teach", [round(float(teach[k == q].mean()), 4) for q in k.unique()], "drift", [round(float(q), 4) for q in drift], flush=True)
    dump(net, args.tag)
    meta = dict(vars(args), parameters=sum(q.numel() for q in net.parameters() if q.requires_grad))
    meta["sha256"] = {s: hashlib.sha256((root / (args.tag + s)).read_bytes()).hexdigest() for s in (".pt", ".onnx")}
    (root / (args.tag + ".json")).write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
