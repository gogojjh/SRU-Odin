"""Fit the recurrent memory and the actor on whole rollouts labelled by the teacher.

Tensor shapes, inputs and outputs of the deployed network stay the same.
usage: sequence_fit.py SOURCE TAG STEPS SEED ROLLOUT_DIR[,DIR...] [--freeze] [--rate X]
SOURCE is a Student state dict or an earlier TAG with its .mem file.
"""

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from torch import nn

import student
from continue_recovery import BUCKETS, SHARE, act_loss, corrupt
from disturb import Walkers, static_walls
from frozen import Actor, Encoder
from locomotion_teacher import AXES, GRID, SCALE, Teacher, to_raw
from sim import D
from student import Student, configure, root

CELL = ("rnn.cells.0.linear_all", "rnn.cells.0.transform_gate", "linear")
QUERY = ("info_proj.0", "info_proj.2", "cross_attn.out_proj")


def route_cost(raw: torch.Tensor, table: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Teacher look-ahead cost of an action, interpolated over its candidate grid.

    Unlike a squared error this punishes an average of two valid detours that hits
    the obstacle between them, and it weighs contacts above small speed errors.
    """
    u = raw.tanh()
    v = torch.stack([torch.where(u[:, 0] > 0, u[:, 0] * SCALE[0], u[:, 0] * 0.60) / scale.clamp_min(0.3), u[:, 1] * SCALE[1], u[:, 2] * SCALE[2]], 1)
    grid = table.view(-1, *(len(a) for a in AXES))
    low, frac = [], []
    for k, a in enumerate(AXES):
        a = torch.tensor(a, device=v.device).float()
        x = torch.minimum(torch.maximum(v[:, k], a[0]), a[-1])
        j = (torch.searchsorted(a, x.detach().contiguous(), right=True) - 1).clamp(0, len(a) - 2)
        low.append(j)
        frac.append((x - a[j]) / (a[j + 1] - a[j]))
    out, n = 0.0, torch.arange(len(v), device=v.device)
    for c in range(8):
        b = [(c >> k) & 1 for k in range(3)]
        w = 1.0
        for k in range(3):
            w = w * (frac[k] if b[k] else 1 - frac[k])
        out = out + w * grid[n, low[0] + b[0], low[1] + b[1], low[2] + b[2]]
    return out


class Memory(nn.Module):
    """Trainable copy of the state query, gated memory and its output layer."""

    def __init__(self, core: Actor):
        super().__init__()
        self.core = [core]
        name = lambda k: k.replace(".", "/")
        self.cell = nn.ParameterDict({name(f"{k}.{s}"): nn.Parameter(core.p[f"{k}.{s}"].clone()) for k in CELL for s in ("weight", "bias")})
        self.query = nn.ParameterDict({name(f"{k}.{s}"): nn.Parameter(core.att[f"{k}.{s}"].clone()) for k in QUERY for s in ("weight", "bias")})

    def lin(self, group: nn.ParameterDict, x: torch.Tensor, key: str) -> torch.Tensor:
        key = key.replace(".", "/")
        return F.linear(x, group[key + "/weight"], group[key + "/bias"])

    def look(self, state: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        core = self.core[0]
        t = F.elu(self.lin(self.query, state, "info_proj.0"))
        t = F.elu(self.lin(self.query, t, "info_proj.2"))
        q = F.linear(t, core.qw, core.qb).reshape(-1, 4, 1, 16)
        key, val = kv.unbind(1)
        v = ((q * key).sum(-1, keepdim=True) * 0.25).softmax(2)
        y = self.lin(self.query, (v * val).sum(2).view(-1, 64), "cross_attn.out_proj")
        return torch.cat([y, state], 1)

    def step(self, mem: torch.Tensor, h: torch.Tensor, c: torch.Tensor):
        i, f, o, g = self.lin(self.cell, torch.cat([mem, h], 1), CELL[0]).chunk(4, 1)
        i, f, o = i.sigmoid(), f.sigmoid(), o.sigmoid()
        tx = self.lin(self.cell, mem, CELL[1])
        f = i * (1 - (1 - f).square()) + (1 - i) * f.square()
        c = f * c + (1 - f) * (tx * g).tanh()
        return o * c.tanh(), c

    def features(self, h: torch.Tensor) -> torch.Tensor:
        return F.elu(self.lin(self.cell, h, "linear"))

    def __call__(self, state, kv, h, c):
        """Same call as frozen.Actor, for rollouts."""
        h, c = self.step(self.look(state, kv), h, c)
        return None, h, c, None

    def visual(self, emb: torch.Tensor) -> torch.Tensor:
        return self.core[0].visual(emb)


def load_memory(path: Optional[Path], core: Actor) -> Memory:
    mem = Memory(core).cuda()
    if path is not None and path.exists():
        mem.load_state_dict(torch.load(path, weights_only=True))
    return mem


def save(net: Student, mem: Memory, tag: str) -> None:
    """Write TAG.pt, TAG.mem and one merged ONNX file."""
    student.dump(net, tag)
    torch.save(mem.state_dict(), root / f"{tag}.mem")
    path = root / f"{tag}.onnx"
    model = onnx.load(path)
    new = {}
    for k, v in mem.cell.items():
        new[k.replace("/", ".")] = v
    for k, v in mem.query.items():
        new["attn_image_net." + k.replace("/", ".")] = v
    seen = set()
    for t in model.graph.initializer:
        if t.name in new:
            value = new[t.name].detach().cpu().numpy()
            if tuple(t.dims) != value.shape:
                raise ValueError(f"Shape changed for {t.name}")
            t.CopyFrom(onnx.numpy_helper.from_array(value, t.name))
            seen.add(t.name)
    if seen != set(new):
        raise ValueError(f"Not in the graph: {set(new) - seen}")
    onnx.save(model, path)


@torch.no_grad()
def load(folder: Path) -> Dict[str, torch.Tensor]:
    """Whole recorded sequences with fresh teacher labels. Tensors are (T, n, ...). Depth and cost tables stay in host memory."""
    cases = json.loads((folder / "cases.json").read_text())
    proof = json.loads((folder / "fast.json").read_text())
    valid = torch.tensor([(p["arrived"] and not p["fall"] and (not p["hit"] or c["family"] == "contact")) or (not p["open"] and not p["hit"] and not p["fall"]) for p, c in zip(proof, cases)], device=D)
    kind = torch.tensor([BUCKETS.index(c["family"] if c["family"] in SHARE else "platforms" if c.get("terrain") else "flat") for c in cases], device=D)
    easy = torch.tensor([c["family"] in ("open", "turn", "passage", "stairs") for c in cases], device=D)
    # Mirror pairs stay on one side of the split.
    group = torch.tensor([int(hashlib.sha256(f"{folder.name}{c['family']}{c['pair']}".encode()).hexdigest(), 16) % 100 for c in cases], device=D)
    teacher, walkers = Teacher(static_walls(cases), **GRID), Walkers(cases)
    out: List[Dict[str, torch.Tensor]] = []
    for path in sorted(folder.glob("*.npz")):
        z = np.load(path)
        get = lambda k: torch.tensor(z[k], device=D)
        state, live, pos, yaw, clear = get("state"), get("live"), get("pos"), get("yaw"), get("clear")
        label, table, scale = [], [], []
        for t in range(len(live)):
            teacher.mob = walkers.state(t * 0.2)
            at = (pos[t, :, :2], yaw[t], state[t][:, [0, 1, 5]])
            label.append(to_raw(teacher.act(*at)[0]))
            cost, _, q = teacher.costs(*at)
            table.append((cost - cost.amin(1, keepdim=True)).clamp_max(4.0).half())
            scale.append(q.half())
        label = torch.stack(label)
        clock = torch.arange(len(live), device=D)[:, None]
        use = live & valid & ((label.abs().amax(2) > 0.02) | (clock % 5 == 0) | (clock < 4))
        weight = use.float() * (1 + 1.0 * (clear < 0.14))
        out.append(dict(state=state.half(), depth=torch.tensor(z["depth"]), label=label.half(), table=torch.stack(table).cpu(), scale=torch.stack(scale), weight=weight.half(), kind=kind, easy=easy, held=group >= 88))
    T = 201
    pad = lambda x: F.pad(x.transpose(0, -1), (0, T - len(x))).transpose(0, -1) if len(x) < T else x[:T]
    join = lambda k: torch.cat([pad(q[k]) if q[k].dim() > 1 else q[k] for q in out], 1 if out[0][k].dim() > 1 else 0)
    data = {k: join(k) for k in out[0]}
    print(folder.name, "valid", int(valid.sum()), "/", len(cases), "sequences", data["state"].shape[1], "held out", int(data["held"].sum()), flush=True)
    return data


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("tag")
    p.add_argument("steps", type=int)
    p.add_argument("seed", type=int)
    p.add_argument("rollouts")
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--plan", type=float, default=0.0, help="weight of the teacher cost loss")
    p.add_argument("--rate", type=float, default=1.0)
    p.add_argument("--batch", type=int, default=96)
    args = p.parse_args()
    configure(args.seed)
    rng = torch.Generator(D).manual_seed(args.seed)
    core, enc = Actor(), Encoder()
    net = Student().cuda()
    net.load_state_dict(torch.load(root / f"{args.source}.pt", weights_only=True), strict=True)
    mem = load_memory(root / f"{args.source}.mem", core)
    start = copy.deepcopy(mem).requires_grad_(False)
    anchor = Student().cuda().eval()
    anchor.load_state_dict(torch.load(root / "steady980.pt", weights_only=True), strict=True)
    old = Memory(core).cuda().requires_grad_(False)
    sets = [load(root / f) for f in args.rollouts.split(",")]
    axis = {k: int(v.dim() > 1) for k, v in sets[0].items()}
    data = {k: torch.cat([s.pop(k) for s in sets], axis[k]) for k in axis}
    pools = [torch.where((data["kind"] == k) & ~data["held"])[0] for k in range(len(BUCKETS))]
    rates = torch.tensor([SHARE[b] if b != "near" else 0 for b in BUCKETS], device=D).float()
    held = torch.where(data["held"])[0]

    def run(m: Memory, n: Student, state, emb, kv, noise: float = 0.0):
        T, B = state.shape[:2]
        look = m.look(state.flatten(0, 1), kv).view(T, B, -1)
        h = c = torch.zeros(B, 512, device=D)
        hs = []
        for t in range(T):
            h, c = m.step(look[t], h, c)
            hs.append(h)
        x = m.features(torch.cat(hs))
        if noise:
            x = x + noise * torch.randn_like(x)
        return n(x, torch.cat([state.flatten(0, 1), emb.flatten(1)], 1)).view(T, B, 3)

    def batch(ix: torch.Tensor, faulty: bool):
        w = data["weight"][:, ix].float()
        T = int(torch.where(w.sum(1) > 0)[0].max()) + 1
        depth = data["depth"][:T, ix.cpu()].to(D).float() * 0.001
        if faulty:
            bad = corrupt(depth.clone(), rng)
            depth = torch.where((torch.rand(len(ix), device=D, generator=rng) < 0.5)[None, :, None, None], bad, depth)
        with torch.no_grad():
            emb = torch.cat([enc(q[:, None]) for q in depth.flatten(0, 1).split(4096)])
            kv = core.visual(emb)
        plan = data["table"][:T, ix.cpu()].to(D).float(), data["scale"][:T, ix].float()
        return data["state"][:T, ix].float(), emb, kv, data["label"][:T, ix].float(), w[:T], plan

    @torch.no_grad()
    def validate() -> Dict[str, float]:
        num, den, bad = (torch.zeros(len(BUCKETS), device=D) for _ in range(3))
        for ix in held.split(128):
            s, e, kv, y, w, plan = batch(ix, False)
            out = run(mem, net, s, e, kv).flatten(0, 1)
            err = act_loss(out, y.flatten(0, 1)).view_as(w) * w
            bad.index_add_(0, data["kind"][ix], (route_cost(out, plan[0].flatten(0, 1), plan[1].flatten()).view_as(w) * w).sum(0))
            num.index_add_(0, data["kind"][ix], err.sum(0))
            den.index_add_(0, data["kind"][ix], w.sum(0))
        return {b: (round(float(num[k] / den[k]), 3), round(float(bad[k] / den[k]), 3)) for k, b in enumerate(BUCKETS) if den[k] > 0}

    groups = [
        {"params": [*net.context.parameters(), *net.patch.parameters()], "lr": 5e-4 * args.rate},
        {"params": list(net.actor.parameters()), "lr": 1.5e-4 * args.rate},
    ]
    if args.freeze:
        mem.requires_grad_(False)
    else:
        groups.append({"params": list(mem.cell.parameters()), "lr": 2e-4 * args.rate})
        groups.append({"params": list(mem.query.parameters()), "lr": 1e-4 * args.rate})
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in groups], total_steps=args.steps, pct_start=0.05, final_div_factor=20)
    print("start", validate(), flush=True)
    usable = torch.tensor([len(q) > 0 for q in pools], device=D)
    trail = 0.0
    for it in range(args.steps):
        pick = torch.multinomial(rates * usable, args.batch, replacement=True, generator=rng)
        ix = torch.stack([pools[k][torch.randint(len(pools[k]), (1,), device=D, generator=rng)][0] for k in pick.tolist()])
        s, e, kv, y, w, plan = batch(ix, True)
        easy = data["easy"][ix]
        with torch.no_grad():
            keep = run(old, anchor, s, e, kv)
        out = run(mem, net, s, e, kv, 0.01)
        err = act_loss(out.flatten(0, 1), y.flatten(0, 1)).view_as(w)
        hold = act_loss(out.flatten(0, 1), keep.flatten(0, 1)).view_as(w)
        if args.plan:
            seconds = route_cost(out.flatten(0, 1), plan[0].flatten(0, 1), plan[1].flatten()).view_as(w)
            err = err + args.plan * seconds
        err = torch.where(easy[None], 0.4 * err + 0.6 * hold, err)
        loss = (err * w).sum() / w.sum()
        # Stay near the released memory unless the data asks for a change.
        pull = sum((a - b).square().sum() for a, b in zip(mem.parameters(), start.parameters()))
        opt.zero_grad()
        (loss + 2e-4 * pull).backward()
        nn.utils.clip_grad_norm_([q for g in groups for q in g["params"]], 0.6)
        opt.step()
        sched.step()
        trail = 0.98 * trail + 0.02 * float(loss)
        if (it + 1) % max(args.steps // 6, 1) == 0:
            print(it + 1, "train %.4f" % (trail / (1 - 0.98 ** (it + 1))), "pull %.3f" % float(pull), "held", validate(), flush=True)
    save(net, mem, args.tag)
    meta = dict(vars(args), sha256={s: hashlib.sha256((root / (args.tag + s)).read_bytes()).hexdigest() for s in (".pt", ".mem", ".onnx")})
    (root / (args.tag + ".json")).write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
