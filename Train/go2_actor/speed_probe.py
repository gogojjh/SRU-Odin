"""Tracking, braking distance and stair behaviour of the frozen locomotion policy at higher speed.

usage: speed_probe.py OUT.json
"""

import json
import sys
import traceback


def main(out: str) -> None:
    import torch
    from physics_fix import patch

    patch()
    from hillrig import Rig
    from landscape import profile
    from sim import T

    speeds = (0.6, 0.8, 1.0, 1.25, 1.5, 1.6)
    rows = [("flat", v, w, None) for v in speeds for w in (0.0, 0.0, 0.4, -0.4, 0.765, -0.765)]
    rows += [("flat", v, 0.0, "side") for v in speeds for _ in range(2)]
    grounds = {"step10": ("step", 0.10, 1, 0.32), "step15": ("step", 0.15, 1, 0.32), "stairs10": ("stairs", 0.10, 4, 0.31), "stairs13": ("stairs", 0.13, 4, 0.31), "slope15": ("slope", 15.0, 1, 1.8)}
    for name, (kind, size, count, run) in grounds.items():
        rows += [(name, v, 0.0, dict(start=s)) for v in speeds for s in (1.0, 1.15, 1.3, 1.45)]
    cases = []
    for name, v, w, extra in rows:
        c = dict(boxes=[[[-3.5, 7.0, 0.0], [-3.3, 7.2, 0.3]]])
        if name != "flat":
            kind, size, count, run = grounds[name]
            c["terrain"] = profile(kind, extra["start"], 3.0, size, count, run, finish=7.6)
        cases.append(c)
    goal = T([[v, 0.27 if e == "side" else 0.0, w] for _, v, w, e in rows])
    reach = T([c["terrain"]["top"] + 1.2 if "terrain" in c else 99.0 for c in cases])
    with torch.no_grad():
        rig = Rig(len(rows), cases)
        rig.sample = False
        rig.reset()
        cmd, braking = torch.zeros_like(goal), torch.zeros(len(rows), dtype=torch.bool, device="cuda")
        log, at = [], torch.full((len(rows),), -1, device="cuda")
        for t in range(45):
            p, R, v, om = rig.read()
            log.append(torch.cat([p, R[:, 2, 2:], v[:, :2], om[:, 2:]], 1))
            braking |= (p[:, 0] > reach) | (t >= 20)
            at = torch.where(braking & (at < 0), t, at)
            cmd = 0.5 * cmd + 0.5 * torch.where(braking[:, None], 0.0, goal)
            rig.advance(cmd)
    log = torch.stack(log)
    res = {}
    for i, (name, v, w, e) in enumerate(rows):
        k = int(at[i])
        x = log[:, i]
        up = float(x[:, 3].min())
        steady = x[max(k - 6, 1) : k]
        gone = float((x[-1, :2] - x[k, :2]).norm())
        first = next((j * 0.2 for j in range(len(x)) if float(x[j, 4]) > 0.9 * v), None)
        res.setdefault(f"{name}{'+vy' if e == 'side' else ''} v={v} |w|={abs(w)}", []).append(dict(vx=float(steady[:, 4].mean()), vy=float(steady[:, 5].mean()), wz=float(steady[:, 6].mean()), stop=gone, t90=first, tilt=up, fall=up < 0.65, passed=float(x[k, 0]) >= float(reach[i]) if name != "flat" else True))
    for k, q in res.items():
        m = lambda f: sum(r[f] for r in q) / len(q)
        print("PROBE %-24s n=%d vx=%.2f vy=%.2f |wz|=%.2f stop=%.2f m t90=%s fall=%d passed=%d mintilt=%.2f" % (k, len(q), m("vx"), m("vy"), sum(abs(r["wz"]) for r in q) / len(q), m("stop"), [r["t90"] for r in q][0], sum(r["fall"] for r in q), sum(r["passed"] for r in q), min(r["tilt"] for r in q)), flush=True)
    with open(out, "x") as f:
        json.dump(res, f)


if __name__ == "__main__":
    argv, sys.argv = sys.argv[1:], sys.argv[:1]
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "width": 320, "height": 240})
    try:
        main(argv[0])
    except BaseException:
        traceback.print_exc()
    finally:
        app.close()
