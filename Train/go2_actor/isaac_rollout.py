"""Closed-loop collection with the frozen locomotion policy. Simulation only.

Run from the external Isaac workspace that provides hillrig, hill_scene and odin.
usage: isaac_rollout.py OUT CASES.json JOB [JOB ...]
JOB is NAME:DRIVER:SPEED:BETA. DRIVER is `teacher`, `original` (the unchanged
upstream policy with the same Go2 command gains), a Student state dict path or an
exported ONNX policy.
"""

import json
import sys
import time
import traceback
from pathlib import Path


def episode(rig, cases, teacher, net, enc, core, speed, beta, seed, sigma=0.0, learn=False):
    import torch
    from disturb import Drift, Faults
    from hill_scene import HillScene
    from odin import body
    from sim import T, start
    from student import features

    from locomotion_teacher import to_raw

    n, steps = len(cases), max(c["limit"] for c in cases)
    torch.manual_seed(seed)
    sc = HillScene(cases, steps=steps + 1, profile="real")
    home, faults, drift = [b.clone() for b in sc.boxes], Faults(cases, seed), Drift(cases)
    rig.sample = False
    rig.movers.rewind()
    rig.reset()
    rig.movers.go()
    p0 = sc.base(*rig.read()[:2])
    get = lambda k: T([c.get(k, 0) for c in cases])
    goal_z = p0[:, 2:] + get("goal_z")[:, None]
    target = T([c["targets"][0] for c in cases]) + p0[:, :2]
    kick, limit = get("kick").bool(), get("limit")
    _, _, _, last, cmd, h, c = start(n)
    live = torch.ones(n, dtype=torch.bool, device="cuda")
    arrived = fall = hit = ~live
    use = torch.rand(n, device="cuda") < beta
    # Learning episodes end at an avoidable contact. Escape layouts continue.
    fragile = learn & ~kick
    keys = "state depth label raw mu value live pos yaw force rootz clear driver".split() + ["x", "o"] * learn
    log = {k: [] for k in keys}
    for t in range(steps + 1):
        root, R, _, _ = rig.read()
        p = sc.base(root, R)
        vel, om = sc.odom(rig, root, R)
        yaw = torch.atan2(R[:, 1, 0], R[:, 0, 0])
        gap = (target - p[:, :2]).norm(dim=1)
        hit = hit | (live & (rig.force > 1.0))
        fall = fall | (live & ((R[:, 2, 2] < 0.65) | (root[:, 2] < 0.15) | (rig.body_force > 1.0)))
        outside = p[:, :2].abs().amax(1) > sc.room - 0.21
        arrived = arrived | (live & (gap <= 0.25) & ~fall)
        live = live & ~arrived & ~fall & ~outside & (t < limit) & ~(fragile & hit)
        vec = body(R, torch.cat([target - p[:, :2], goal_z - p[:, 2:]], 1))
        dist = vec.norm(dim=1, keepdim=True) + 1e-6
        state = torch.cat([vel, om, -R[:, 2], last, vec / dist, dist.log1p()], 1)
        rig.movers.walk.move(sc.boxes, home, t * 0.2)
        teacher.mob = rig.movers.walk.state(t * 0.2)
        img = faults.see(sc.depth(root, R, t), t)
        emb = enc(img)
        h0, c0 = h, c
        base, h, c, _ = core(state, core.visual(emb), h, c)
        x = core.features(h) if hasattr(core, "features") else features(core, h)
        v, value = teacher.act(p[:, :2] - p0[:, :2], yaw, torch.cat([vel[:, :2], om[:, 2:]], 1), speed)
        label = to_raw(v)
        o = torch.cat([state, emb.flatten(1)], 1)
        if isinstance(net, tuple):
            mu, h, c = net[0](o, h0, c0)
        else:
            mu = label if net is None else base if net == "original" else net(x, o)
        if t % 8 == 0:
            use = torch.rand(n, device="cuda") < beta
        raw = torch.where(use[:, None], label, mu + sigma * torch.randn_like(mu))
        pushing = kick & ~hit & (t < 22)
        push = torch.zeros_like(raw)
        push[:, 0] = to_raw(T([[0.38, 0.0, 0.0]]))[0, 0]
        raw = torch.where(pushing[:, None], push, raw)
        raw, led = drift.apply(raw, t)  # these steps are not the driver's and are not trained on
        pushing = pushing | led
        at = [q[:, None] for q in (p[:, 0] - p0[:, 0], p[:, 1] - p0[:, 1], yaw)]
        clear = teacher.clearance(torch.arange(n, device="cuda"), *at).minimum(teacher.moving(*at, 0.0))[:, 0]
        row = (state, (img[:, 0] * 1000).round().short(), label, raw, mu, value, live & ~pushing, p - p0, yaw, rig.force.clone(), root[:, 2], clear, use | pushing)
        if learn:
            row = (row[0], row[1][:, :1, :1]) + row[2:] + (x, o)
        for k, q in zip(log, row):
            log[k].append(q.clone())
        if t == steps or not live.any():
            break
        last = raw * live[:, None]
        h, c = h * live[:, None], c * live[:, None]
        cmd = (0.5 * cmd + 0.5 * sc.control(raw)) * live[:, None]
        rig.advance(faults.drive(cmd) * live[:, None])
    out = {k: torch.stack(v) for k, v in log.items()}
    out.update(arrived=arrived, fall=fall, hit=hit, open=teacher.open)
    return out


def summarize(cases, out):
    import numpy as np

    get = lambda k: out[k].cpu().numpy()
    pos, live = get("pos"), get("live")
    end = np.maximum(live.sum(0), get("live").shape[0] - 1 - np.argmax(live[::-1], 0))
    end = np.minimum(end, len(pos) - 1)
    ok = get("arrived") & ~get("fall")
    rows = []
    for i, c in enumerate(cases):
        k = end[i]
        seg = pos[max(k - 5, 0) : k + 1, i, :2]
        slow = len(seg) > 1 and np.linalg.norm(np.diff(seg, axis=0), axis=1).max() * 5 <= 0.10
        t = c.get("terrain")
        zone = "flat" if not t else "foot" if pos[k, i, 0] < t["start"] else "stair" if pos[k, i, 0] < t["top"] else "top"
        rows.append(dict(id=i, family=c["family"], layout=c.get("layout", c["kind"]), open=bool(get("open")[i]), arrived=bool(ok[i]), hit=bool(get("hit")[i]), fall=bool(get("fall")[i]), slow=bool(slow), zone=zone, seconds=round(k * 0.2, 1), minclear=round(float(get("clear")[: k + 1, i].min()), 3)))
    return rows


def table(rows):
    groups = {}
    for r in rows:
        g = groups.setdefault((r["family"], r["layout"] if r["family"] == "landing" else "", "open" if r["open"] else "closed"), [0] * 7)
        clean = not r["hit"] and not r["fall"]
        for j, q in enumerate((1, r["arrived"] and clean, r["arrived"], r["hit"], r["fall"], r["slow"] and clean and not r["arrived"], r["zone"] == "foot")):
            g[j] += int(q)
    for k, g in groups.items():
        print("  %-32s n=%3d clean=%3d arrived=%3d hit=%3d fall=%2d held=%3d foot=%3d" % (" ".join(k), *g), flush=True)


def main(args):
    import numpy as np
    import torch
    from physics_fix import patch

    patch()
    from hillrig import Rig

    from frozen import Actor, Encoder
    from disturb import Movers, Walkers, static_walls
    from locomotion_teacher import GRID, Teacher
    from sequence_fit import load_memory
    from student import Student

    root = Path(args[0])
    root.mkdir(exist_ok=False)
    cases = json.loads(Path(args[1]).read_text())
    (root / "cases.json").write_text(json.dumps(cases))
    with torch.no_grad():
        t = time.time()
        teacher = Teacher(static_walls(cases), **GRID)
        print("TEACHER", round(time.time() - t, 1), "s open", int(teacher.open.sum()), "/", len(cases), flush=True)
        rig, core, enc = Rig(len(cases), cases), Actor(), Encoder()
        rig.movers = Movers(rig, Walkers(cases))
        for j, job in enumerate(args[2:]):
            name, driver, speed, beta = job.split(":")
            net, view = driver if driver == "original" else None, core
            if driver.endswith(".onnx"):
                from ood_eval import policy
                from frozen import session

                net = (policy(driver, session),)
            elif driver not in ("teacher", "original"):
                net = Student().cuda().eval()
                net.load_state_dict(torch.load(driver, weights_only=True))
                view = load_memory(Path(driver).with_suffix(".mem"), core)
            t = time.time()
            out = episode(rig, cases, teacher, net, enc, view, float(speed), float(beta), 900 + j)
            rows = summarize(cases, out)
            print("JOB", job, round(time.time() - t, 1), "s", flush=True)
            table(rows)
            (root / (name + ".json")).write_text(json.dumps(rows))
            with (root / (name + ".npz")).open("xb") as f:
                np.savez(f, **{k: v.cpu().numpy() for k, v in out.items()})
    (root / "done").write_text("ok\n")


if __name__ == "__main__":
    argv = sys.argv[1:]
    sys.argv = sys.argv[:1]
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
