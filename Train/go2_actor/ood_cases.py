"""Out-of-distribution layouts. None of these families was used in training or selection.

Every scene has a mirrored partner. Fields beyond the usual case format are
`mover(s)` (box index, velocity, start delay, travel) and `sensor` (fault).

usage: ood_cases.py {1|2|3} SEED PAIRS OUT.json
Suite 1 guided the second training round and is used for model selection with
other seeds. Suite 2 was written before that round and is run once at the end.
Suite 3 holds the narrow stair families of the Landing v4 round. Those are no
longer unseen: training of that round covers narrow platforms and side approaches.
`drift` is a scripted opening, see disturb.Drift.
"""

import json
import math
import sys
from typing import Callable, Dict, List

import numpy as np

from cases import make
from landscape import profile, reflect, wall

GROUPS = {
    "pillars": "layout", "poles": "layout", "gap": "layout", "longwall": "layout", "corner": "layout",
    "behind": "layout", "slalom": "layout", "table": "height", "lintel": "height",
    "crossing": "moving", "oncoming": "moving",
    "dropout": "sensor", "blackout": "sensor", "latency": "sensor",
    "stairslalom": "stairs", "stairfoot": "stairs",
}

GROUPS2 = {
    "pocket": "layout", "diagonal": "layout", "junction": "layout", "island": "layout", "zigzag": "layout",
    "chairs": "height", "shelf": "height", "standstill": "moving", "twowalkers": "moving",
    "shortrange": "sensor", "patches": "sensor", "pitch": "sensor", "odomnoise": "sensor",
    "stairpillars": "stairs", "narrowstairs": "stairs",
}

GROUPS3 = {"narrowstairs": "stairs", "narrowoblique": "stairs"}


def base(x: float, y: float, boxes: List, limit: int = 220, **kw) -> Dict:
    d = math.hypot(x, y)
    return dict(targets=[[x, y]], angle=math.degrees(math.atan2(y, x)), dist=d, reference_m=d, boxes=boxes, limit=limit, room=7.4, group=3, level=0, goal_z=0.0, ceiling=3.2, **kw)


def scatter(u, rng, size, height, count) -> Dict:
    gx, gy = u(5.2, 6.2), u(-0.4, 0.4)
    pts, boxes = [], []
    for _ in range(4000):
        p = np.array([u(0.95, gx - 0.65), u(-1.7, 1.7)])
        s = u(*size)
        if len(pts) < count and all(np.hypot(*(p - q)) > 0.82 + (s + r) / 2 for q, r in pts):
            pts.append((p, s))
            boxes.append(wall(p[0] - s / 2, p[1] - s / 2, p[0] + s / 2, p[1] + s / 2, u(*height)))
    return base(gx, gy, boxes)


def pillars(u, rng):
    return scatter(u, rng, (0.12, 0.32), (0.6, 1.6), 13)


def poles(u, rng):
    return scatter(u, rng, (0.035, 0.06), (0.4, 1.1), 14)


def gap(u, rng):
    x, c, w, t = u(1.2, 2.2), u(-0.35, 0.35), u(0.62, 0.78), u(0.12, 0.3)
    return base(x + t + u(1.1, 1.8), u(-0.3, 0.3), [wall(x, -5, x + t, c - w / 2, 1.5), wall(x, c + w / 2, x + t, 5, 1.5)])


def longwall(u, rng):
    x, t = u(1.4, 2.1), u(0.15, 0.3)
    return base(x + t + u(1.0, 1.8), 0.0, [wall(x, -u(2.6, 3.4), x + t, u(1.3, 2.1), 1.5)])


def corner(u, rng):
    w, length = u(1.1, 1.4), u(2.0, 3.0)
    side, t = u(1.7, 2.5), 0.15
    h, end = w / 2, length + w
    boxes = [
        wall(-0.7, -h - t, end + t, -h, 1.5),
        wall(-0.7, h, length, h + t, 1.5),
        wall(end, -h, end + t, side + 0.7, 1.5),
        wall(length - t, h + t, length, side + 0.7, 1.5),
        wall(-0.7 - t, -h - t, -0.7, h + t, 1.5),
    ]
    return base(length + h, side, boxes)


def behind(u, rng):
    a, d, s = math.radians(u(130, 176)), u(2.2, 2.9), u(0.35, 0.6)
    x, y = d * math.cos(a), d * math.sin(a)
    mx, my = 0.55 * x, 0.55 * y
    return base(x, y, [wall(mx - s / 2, my - s / 2, mx + s / 2, my + s / 2, u(0.5, 1.4))])


def slalom(u, rng):
    boxes, x, sign = [], u(1.1, 1.4), 1
    for _ in range(4):
        z = u(-0.05, 0.15)
        b = wall(x, -3.2, x + 0.18, z, 1.45)
        boxes.append(b if sign > 0 else reflect([b])[0])
        x, sign = x + u(1.25, 1.45), -sign
    return base(min(x + 0.2, 7.0), 0.0, boxes)


def table(u, rng):
    x, y, a, b, z = u(1.3, 1.9), u(-0.2, 0.2), u(0.6, 0.9), u(0.8, 1.3), u(0.36, 0.56)
    boxes = [wall(x, y - b / 2, x + a, y + b / 2, z + 0.04, z)]
    for lx in (x, x + a - 0.05):
        for ly in (y - b / 2, y + b / 2 - 0.05):
            boxes.append(wall(lx, ly, lx + 0.05, ly + 0.05, z))
    return base(x + a + u(1.0, 1.7), 0.0, boxes)


def lintel(u, rng):
    x, t, w = u(1.2, 2.2), u(0.15, 0.4), u(0.55, 0.8)
    boxes = [wall(x, -w, x + t, w, 2.6, u(0.92, 1.15)), wall(x, -3.5, x + t, -w, 2.6), wall(x, w, x + t, 3.5, 2.6)]
    return base(x + t + u(1.1, 1.8), 0.0, boxes)


def crossing(u, rng):
    x, v, s = u(1.3, 2.4), u(0.35, 0.7), 0.36
    y0 = 1.9
    # The walker reaches the straight course when an unhindered robot would be there.
    delay = max(0.0, x / 0.5 + u(-0.6, 0.6) - y0 / v)
    c = base(x + u(1.5, 2.2), 0.0, [wall(x - s / 2, y0 - s / 2, x + s / 2, y0 + s / 2, 1.7)])
    c["mover"] = dict(box=0, vel=[0.0, -v], delay=delay, travel=2 * y0)
    return c


def oncoming(u, rng):
    x, v, s, y = u(4.2, 5.2), u(0.3, 0.55), 0.36, u(-0.15, 0.15)
    c = base(u(3.4, 4.2), 0.0, [wall(x - s / 2, y - s / 2, x + s / 2, y + s / 2, 1.7)])
    c["mover"] = dict(box=0, vel=[-v, 0.0], delay=0.0, travel=x + 2.0)
    return c


def sensed(kind: str) -> Callable:
    def f(u, rng):
        c = next(iter(make(int(rng.integers(1 << 30)), 1, [["low", "chicane", "door"][int(rng.integers(3))]])))
        x, y = c["targets"][0]
        d = base(x, y, c["boxes"], limit=130)
        d["sensor"] = dict(kind=kind, rate=u(0.4, 0.6), first=int(rng.integers(4, 12)), every=int(rng.integers(14, 20)), length=5)
        if kind in GROUPS2:
            d["sensor"] = dict(kind=kind, cap=u(1.2, 2.0), hole=u(0.2, 0.4), pitch=u(4, 7) * (1 if rng.integers(2) else -1), sigma=u(0.12, 0.22))
        return d

    return f


def platform(u, rng):
    k = int(rng.integers(3))
    kind = ["step", "stairs", "slope"][k]
    size, count, run = [(u(0.08, 0.15), 1, 0.32), (u(0.08, 0.13), int(rng.integers(3, 6)), u(0.28, 0.34)), (u(8, 18), 1, u(1.2, 2.0))][k]
    return kind, size, count, run


def stairslalom(u, rng):
    kind, size, count, run = platform(u, rng)
    t = profile(kind, u(0.9, 1.3), u(1.9, 2.3), size, count, run, finish=7.6)
    h, e, w = t["height"], t["top"], t["width"] / 2
    a = e + u(0.75, 0.95)
    b = a + 0.2 + u(1.15, 1.35)
    z = u(-0.12, 0.02)
    boxes = [wall(a, -w, a + 0.2, z, h + 1.2, h), wall(b, -z, b + 0.2, w, h + 1.2, h)]
    c = base(min(b + 0.2 + u(0.8, 1.1), 7.0), 0.0, boxes)
    c.update(terrain=t, goal_z=h)
    return c


def stairfoot(u, rng):
    kind, size, count, run = platform(u, rng)
    t = profile(kind, u(2.3, 2.7), u(2.4, 3.2), size, count, run, finish=7.6)
    x, s = u(0.95, 1.15), u(-0.12, 0.12)
    c = base(t["top"] + u(0.9, 1.3), 0.0, [wall(x, s - 0.28, x + 0.25, s + 0.28, u(0.4, 1.3))])
    c.update(terrain=t, goal_z=t["height"])
    return c


def pocket(u, rng):
    """A pocket that opens towards the robot, with the goal behind it."""
    x, w, d, t = u(1.0, 1.5), u(0.62, 0.95), u(0.9, 1.6), 0.15
    side = u(-0.2, 0.2)
    boxes = [wall(x, side - w - t, x + d, side - w, 1.4), wall(x, side + w, x + d, side + w + t, 1.4), wall(x + d, side - w - t, x + d + t, side + w + t, 1.4)]
    return base(x + d + t + u(0.9, 1.6), side * 0.5, boxes)


def diagonal(u, rng):
    """A slanted wall made of short steps."""
    x, y, k, s = u(1.0, 1.4), u(-1.5, -1.1), int(rng.integers(7, 10)), u(0.2, 0.26)
    boxes = [wall(x + i * s, y + i * 0.3, x + i * s + s + 0.12, y + i * 0.3 + 0.32, 1.4) for i in range(k)]
    return base(x + k * s + u(0.6, 1.1), u(-0.3, 0.3), boxes)


def junction(u, rng):
    """A T junction. Both arms look alike, the goal is in one of them."""
    h, stem, arm, t = u(0.55, 0.72), u(1.5, 2.4), u(1.6, 2.4), 0.15
    w = u(1.1, 1.45)
    boxes = [
        wall(-0.7, h, stem, h + t, 1.5),
        wall(-0.7, -h - t, stem, -h, 1.5),
        wall(-0.7 - t, -h - t, -0.7, h + t, 1.5),
        wall(stem + w, -3.4, stem + w + t, 3.4, 1.5),
        wall(stem - t, h + t, stem, 3.4, 1.5),
        wall(stem - t, -3.4, stem, -h - t, 1.5),
    ]
    return base(stem + w / 2, arm, boxes)


def island(u, rng):
    """Pillars standing inside a corridor."""
    h, n = u(0.95, 1.2), 3
    length = u(4.6, 5.6)
    boxes = [wall(-0.6, h, length + 0.6, h + 0.15, 1.5), wall(-0.6, -h - 0.15, length + 0.6, -h, 1.5)]
    for i in range(n):
        x, s, y = 1.1 + i * (length - 1.8) / n + u(0, 0.25), u(0.2, 0.36), u(-0.3, 0.3)
        boxes.append(wall(x, y - s / 2, x + s, y + s / 2, u(0.6, 1.5)))
    return base(length, 0.0, boxes)


def zigzag(u, rng):
    """A closed corridor with two right-angle turns."""
    w, a, b, t = u(1.1, 1.35), u(1.4, 2.0), u(1.3, 1.9), 0.15
    h = w / 2
    boxes = [
        wall(-0.7, -h - t, a + w + t, -h, 1.5),
        wall(-0.7, h, a, h + t, 1.5),
        wall(a + w, -h, a + w + t, h + b - w, 1.5),
        wall(a - t, h + t, a, h + b + t, 1.5),
        wall(a - t, h + b, a + w + 2.2, h + b + t, 1.5),
        wall(a + w, h + b - w - t, a + w + 2.2, h + b - w, 1.5),
        wall(-0.7 - t, -h - t, -0.7, h + t, 1.5),
    ]
    return base(a + w + u(1.0, 1.7), h + b - w / 2, boxes)


def chairs(u, rng):
    boxes = []
    for i in range(3):
        x, y, s, z = 1.2 + i * 1.35 + u(0, 0.2), (-1) ** i * u(0.0, 0.3), u(0.38, 0.46), u(0.4, 0.47)
        boxes.append(wall(x, y, x + s, y + s, z + 0.04, z))
        boxes.append(wall(x + s - 0.04, y, x + s, y + s, z + 0.5, z + 0.04))
        for a in (0, s - 0.04):
            for b in (0, s - 0.04):
                boxes.append(wall(x + a, y + b, x + a + 0.04, y + b + 0.04, z))
    return base(u(5.2, 5.8), 0.0, boxes)


def shelf(u, rng):
    """A wall with a shelf at trunk height that sticks out into the straight path."""
    x, y, d, z = u(1.2, 1.8), u(0.45, 0.6), u(0.5, 0.75), u(0.3, 0.42)
    length = u(0.8, 1.6)
    boxes = [wall(x - 0.4, y, x + length + 0.4, y + 0.15, 1.5), wall(x, y - d, x + length, y, z + 0.06, z)]
    return base(x + length + u(1.0, 1.6), 0.0, boxes)


def standstill(u, rng):
    """A walker that steps into the straight path and stays there."""
    x, v, s = u(1.5, 2.6), u(0.35, 0.7), 0.4
    c = base(x + u(1.5, 2.1), 0.0, [wall(x - s / 2, 1.5 - s / 2, x + s / 2, 1.5 + s / 2, 1.7)])
    c["mover"] = dict(box=0, vel=[0.0, -v], delay=u(0.0, 1.5), travel=1.5 + u(-0.1, 0.1))
    return c


def twowalkers(u, rng):
    s, boxes, movers = 0.36, [], []
    for i, x in enumerate((u(1.4, 1.9), u(2.9, 3.4))):
        side, v = (1, -1)[i], u(0.3, 0.6)
        boxes.append(wall(x - s / 2, side * 1.8 - s / 2, x + s / 2, side * 1.8 + s / 2, 1.7))
        movers.append(dict(box=i, vel=[0.0, -side * v], delay=max(0.0, x / 0.5 + u(-0.8, 0.8) - 1.8 / v), travel=3.6))
    c = base(u(4.3, 4.9), 0.0, boxes)
    c["movers"] = movers
    return c


def stairpillars(u, rng):
    kind, size, count, run = platform(u, rng)
    t = profile(kind, u(0.9, 1.3), u(2.6, 3.0), size, count, run, finish=7.6)
    h, e = t["height"], t["top"]
    boxes = []
    for i in range(3):
        x, s, y = e + 0.75 + i * 0.95 + u(0, 0.15), u(0.15, 0.3), u(-0.6, 0.6)
        boxes.append(wall(x, y - s / 2, x + s, y + s / 2, h + u(0.5, 1.2), h))
    c = base(min(e + 4.1, 6.9), 0.0, boxes)
    c.update(terrain=t, goal_z=h)
    return c


def narrowstairs(u, rng):
    kind, size, count, run = platform(u, rng)
    t = profile(kind, u(0.9, 1.6), u(1.0, 1.35), size, count, run, finish=7.6)
    c = base(t["top"] + u(1.2, 2.2), 0.0, [])
    c.update(terrain=t, goal_z=t["height"])
    return c


def narrowoblique(u, rng):
    """Narrow stairs or slope of at least 0.3 m that the robot first walks past at an angle."""
    k = int(rng.integers(2))
    size, count, run = [(u(0.08, 0.13), int(rng.integers(4, 6)), u(0.28, 0.34)), (u(11, 18), 1, u(1.6, 2.0))][k]
    start = u(1.7, 2.6)
    x = start + (run if k else (count - 1) * run) + u(1.2, 2.2)
    # Walls within the 8 m depth range (the platform ends at the far wall), or a large room where none is seen.
    room = 14.0 if u(0, 1) < 0.5 else max(x + 0.8, u(5.0, 7.4))
    t = profile(["stairs", "slope"][k], start, u(1.0, 1.35), size, count, run, finish=min(room + 0.2, 13.4))
    c = base(x, 0.0, [], limit=250)
    # Turn while walking, then straight on until 0.6 to 1.0 m before the first riser, 0.3 to 1.1 m off the axis.
    straight = max(2, round((start - u(0.6, 1.0) - 0.5) / 0.1))
    c.update(terrain=t, goal_z=t["height"], room=room, drift=[[0.5, 0.0, u(0.45, 0.6), 6], [0.6, 0.0, 0.0, straight]])
    return c


def mirror(c: Dict) -> Dict:
    m = dict(c, boxes=reflect(c["boxes"]), angle=-c["angle"], targets=[[c["targets"][0][0], -c["targets"][0][1]]], sign=-1)
    if "mover" in c:
        vx, vy = c["mover"]["vel"]
        m["mover"] = dict(c["mover"], vel=[vx, -vy])
    if "movers" in c:
        m["movers"] = [dict(q, vel=[q["vel"][0], -q["vel"][1]]) for q in c["movers"]]
    if "drift" in c:
        m["drift"] = [[vx, -vy, -wz, k] for vx, vy, wz, k in c["drift"]]
    return m


def generate(seed: int, pairs: int, groups: Dict[str, str] = GROUPS) -> List[Dict]:
    """`pairs` mirror pairs for each family, in table order."""
    rows = []
    for k, name in enumerate(groups):
        rng = np.random.default_rng([seed, k])
        make_one = sensed(name) if groups[name] == "sensor" else globals()[name]
        for j in range(pairs):
            c = make_one(rng.uniform, rng)
            c.update(family=name, kind=name, pair=j, seed=int(rng.integers(1 << 30)), sign=1)
            rows += [c, mirror(c)]
    return rows


if __name__ == "__main__":
    suite = {"1": GROUPS, "2": GROUPS2, "3": GROUPS3}[sys.argv[1]]
    with open(sys.argv[4], "x") as f:
        json.dump(generate(int(sys.argv[2]), int(sys.argv[3]), suite), f)
