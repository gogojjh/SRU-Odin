"""Closed-loop evaluation of ONNX policies on out-of-distribution layouts.

usage: ood_eval.py OUT CASES.json NAME[@VX]=MODEL.onnx [...] [planner]
VX is the forward speed limit of the command calibration, default 1.5 m/s.
Every policy sees identical scenes, sensor faults and moving obstacles, and the
same Go2 command gains. `planner` runs the privileged route planner as a reference.
Write the scene file with ood_cases.py.
"""

import json
import math
import os
import sys
import time
import traceback
from pathlib import Path


def policy(path, onnx_session):
    import torch

    net = onnx_session(path)

    def act(obs, h, c, *_):
        raw, h, c = net.run(None, dict(obs=obs.cpu().numpy(), h_in=h[None].cpu().numpy(), c_in=c[None].cpu().numpy()))
        return tuple(torch.as_tensor(q, device="cuda") for q in (raw, h[0], c[0]))

    return act


def episode(rig, movers, cases, ref, enc, act):
    import numpy as np
    import torch
    from disturb import Drift, Faults
    from hill_scene import HillScene
    from odin import body
    from locomotion_teacher import drive
    from sim import T, start

    n, steps = len(cases), max(c["limit"] for c in cases)
    faults, drift = Faults(cases), Drift(cases)
    sc = HillScene(cases, steps=steps + 1, profile="real")
    home = [b.clone() for b in sc.boxes]
    rig.sample = False
    movers.rewind()
    rig.reset()
    movers.go()
    rig.sample, rig.trace = True, []
    p0 = sc.base(*rig.read()[:2])
    goal_z = p0[:, 2:] + T([c["goal_z"] for c in cases])[:, None]
    target = T([c["targets"][0] for c in cases]) + p0[:, :2]
    limit = T([c["limit"] for c in cases])
    rise = T([c["terrain"]["height"] * (-1 if c["terrain"].get("down") else 1) if c.get("terrain") else 0.0 for c in cases])
    kick = torch.tensor([bool(c.get("kick")) for c in cases], device="cuda")
    shove = T([[math.atanh(0.38 / 1.1 / drive[0]), 0.0, 0.0]])
    _, _, _, last, cmd, h, c = start(n)
    live = torch.ones(n, dtype=torch.bool, device="cuda")
    arrived = fall = hit = ~live
    stop = torch.full((n,), steps, device="cuda")
    peak, low = torch.zeros(n, device="cuda"), torch.full((n,), 9.0, device="cuda")
    log = {k: [] for k in ("pos", "yaw", "force", "cmd", "depth")}
    idx = torch.arange(n, device="cuda")
    for t in range(steps + 1):
        root, R, _, _ = rig.read()
        p = sc.base(root, R)
        vel, om = sc.odom(rig, root, R)
        yaw = torch.atan2(R[:, 1, 0], R[:, 0, 0])
        gap = (target - p[:, :2]).norm(dim=1)
        rel = p - p0
        touch = torch.maximum(rig.force, rig.body_force)
        peak = torch.where(live, torch.maximum(peak, touch), peak)
        hit = hit | (live & (touch > 1.0))
        fall = fall | (live & ((R[:, 2, 2] < 0.65) | (root[:, 2] < 0.15)))
        level = (p[:, 2] - p0[:, 2] - rise).abs() < 0.10
        arrived = arrived | (live & (gap <= 0.25) & level & ~fall)
        low = torch.where(live, low.minimum(ref.clearance(idx, rel[:, :1], rel[:, 1:2], yaw[:, None])[:, 0]), low)
        now = live & ~arrived & ~fall & (t < limit)
        stop = torch.where(live & ~now, t, stop)
        live = now
        for k, q in zip(log, (rel, yaw, rig.force.clone(), cmd)):
            log[k].append(q.clone())
        if t == steps or not live.any():
            break
        movers.walk.move(sc.boxes, home, t * 0.2)
        ref.mob = movers.walk.state(t * 0.2)
        seen = faults.see(sc.depth(root, faults.tilt(R), t), t)
        if os.getenv("KEEP_DEPTH"):  # needed for videos only
            log["depth"].append((seen[:, 0] * 1000).round().short().cpu())
        vel, om = faults.odom(vel), faults.odom(om)
        vec = body(R, torch.cat([target - p[:, :2], goal_z - p[:, 2:]], 1))
        dist = vec.norm(dim=1, keepdim=True) + 1e-6
        state = torch.cat([vel, om, -R[:, 2], last, vec / dist, dist.log1p()], 1)
        raw, h, c = act(torch.cat([state, enc(seen).flatten(1)], 1), h, c, rel[:, :2], yaw, torch.cat([vel[:, :2], om[:, 2:]], 1))
        raw = torch.where((kick & ~hit & (t < 22))[:, None], shove, raw)  # imposed first contact
        raw, _ = drift.apply(raw, t)  # scripted walk off the stair axis
        last, h, c = raw * live[:, None], h * live[:, None], c * live[:, None]
        cmd = (0.5 * cmd + 0.5 * sc.control(raw)) * live[:, None]
        rig.advance(faults.drive(cmd) * live[:, None])
    print("MOVER error m", round(movers.error(), 4), flush=True)
    out = {k: torch.stack(v).cpu().numpy() for k, v in log.items() if v}
    out["joints"] = torch.stack(rig.trace).cpu().numpy()
    rows = []
    for i, case in enumerate(cases):
        k = int(stop[i])
        seg = out["pos"][: k + 1, i, :2]
        travel = float(((seg[1:] - seg[:-1]) ** 2).sum(1).__pow__(0.5).sum())
        tail = seg[-6:]
        pace = ((seg[1:] - seg[:-1]) ** 2).sum(1) ** 0.5 * 5
        top = float(np.convolve(pace, np.ones(5) / 5, "valid").max()) if k >= 5 else 0.0
        rows.append(dict(id=i, family=case["family"], pair=case["pair"], kick=bool(case.get("kick")), sign=case["sign"], open=bool(ref.open[i]), arrived=bool(arrived[i]), hit=bool(hit[i]), fall=bool(fall[i]), seconds=round(k * 0.2, 1), travel=round(travel, 2), top=round(top, 2), last=round(float(pace[-1]) if k else 0.0, 2), gap=round(float(((seg[-1] - case["targets"][0]) ** 2).sum() ** 0.5), 2), peak=round(float(peak[i]), 1), minclear=round(float(low[i]), 3), still=bool(((tail[-1] - tail[0]) ** 2).sum() ** 0.5 < 0.1)))
    return out, rows


def good(r):
    """Contact-free arrival. Closed layouts: a contact-free stop. Imposed contacts: recovery."""
    if r["fall"]:
        return False
    if r["kick"]:
        return r["arrived"]
    return not r["hit"] and (r["arrived"] or (not r["open"] and r["still"]))


def main(args):
    import numpy as np
    import torch
    from physics_fix import patch

    patch()
    from hillrig import Rig

    from frozen import Encoder, session
    from locomotion_teacher import GRID, VX, Teacher, drive, to_raw
    from disturb import Movers, Walkers, static_walls

    root = Path(args[0])
    root.mkdir(exist_ok=False)
    cases = json.loads(Path(args[1]).read_text())
    families = list(dict.fromkeys(c["family"] for c in cases))
    (root / "cases.json").write_text(json.dumps(cases))
    with torch.no_grad():
        t = time.time()
        ref = Teacher(static_walls(cases), **GRID)
        shut = [c["family"] for c, o in zip(cases, ref.open.tolist()) if not o]
        print("PLANNER", round(time.time() - t, 1), "s, no route:", {f: shut.count(f) for f in set(shut)}, flush=True)
        rig, enc = Rig(len(cases), cases), Encoder()
        movers = Movers(rig, Walkers(cases))
        for job in args[2:]:
            name, _, path = job.partition("=")
            name, _, limit = name.partition("@")
            drive[0] = float(limit or VX)
            if name == "planner":
                act = lambda o, h, c, p, yaw, v: (to_raw(ref.act(p, yaw, v)[0]), h, c)
            else:
                act = policy(path, session)
            t = time.time()
            out, rows = episode(rig, movers, cases, ref, enc, act)
            print("JOB", name, round(time.time() - t, 1), "s", flush=True)
            for f in families:
                q = [r for r in rows if r["family"] == f]
                clean = sum(good(r) for r in q)
                done = [r for r in q if r["arrived"]] or [dict(travel=0, seconds=1, top=0, last=0)]
                pace = sum(r["travel"] for r in done) / sum(r["seconds"] for r in done)
                print("  %-12s n=%2d clean=%2d arrived=%2d hit=%2d fall=%2d still=%2d mean=%.2f top=%.2f last=%.2f" % (f, len(q), clean, *(sum(r[k] for r in q) for k in ("arrived", "hit", "fall", "still")), pace, max(r["top"] for r in done), sum(r["last"] for r in done) / len(done)), flush=True)
            (root / f"{name}.json").write_text(json.dumps(rows))
            np.savez(root / f"{name}.npz", **out)
    (root / "done").write_text("ok\n")


if __name__ == "__main__":
    argv, sys.argv = sys.argv[1:], sys.argv[:1]
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "width": 320, "height": 240})
    try:
        import torch

        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        main(argv)
        print("BATCH_DONE", flush=True)
    except BaseException:
        traceback.print_exc()
    finally:
        app.close()
