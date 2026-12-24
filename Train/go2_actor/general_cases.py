"""Broad procedural scenes for the second training round.

One generator covers arbitrary boxes, walls, rooms and platforms instead of a list
of named layouts, so no evaluation family is reproduced on purpose.
usage: general_cases.py SEED OUT.json blocks=N rooms=N platforms=N walkers=N halls=N descents=N [old=N]
Counts are mirror pairs. `old` adds the first-round families.
"""

import json
import math
import sys
from typing import Dict, List

import numpy as np
from scipy import ndimage

from landscape import profile, wall
from ood_cases import mirror

CELL, X0, Y0, NX, NY = 0.05, -3.6, -4.6, 346, 185
GX, GY = np.meshgrid(X0 + CELL * np.arange(NX), Y0 + CELL * np.arange(NY), indexing="ij")


def scene(x: float, y: float, boxes: List, limit: int = 170, **kw) -> Dict:
    d = math.hypot(x, y)
    return dict(targets=[[x, y]], angle=math.degrees(math.atan2(y, x)), dist=d, reference_m=d, boxes=boxes, limit=limit, room=7.4, group=3, level=0, goal_z=0.0, ceiling=3.2, **kw)


def free(c: Dict, margin: float) -> np.ndarray:
    ok = np.ones_like(GX, bool)
    for lo, hi in c["boxes"]:
        if lo[2] < 0.8 or c.get("terrain"):
            ok &= np.hypot(GX - GX.clip(lo[0], hi[0]), GY - GY.clip(lo[1], hi[1])) > margin
    if c.get("terrain"):
        t = c["terrain"]
        on = GX < t["top"] + 0.3 if t.get("down") else GX > t["start"] - 0.3
        ok &= ~(on & (np.abs(GY) > t["width"] / 2 - margin - 0.02))
    return ok


def cell(x: float, y: float):
    return round((x - X0) / CELL), round((y - Y0) / CELL)


def passable(c: Dict) -> bool:
    area = ndimage.label(free(c, 0.27))[0]
    a, b = area[cell(0, 0)], area[cell(*c["targets"][0])]
    return bool(a and a == b)


def blocked(c: Dict) -> bool:
    x, y = c["targets"][0]
    ok = free(c, 0.2)
    return not all(ok[cell(x * s, y * s)] for s in np.linspace(0, 1, 60))


def fits(lo, hi, x: float, y: float) -> bool:
    """Leave room for the standing robot and for arriving at the goal."""
    near = lambda px, py: math.hypot(px - min(max(px, lo[0]), hi[0]), py - min(max(py, lo[1]), hi[1]))
    return min(near(s, 0) for s in (-0.23, 0, 0.23)) > 0.31 and near(x, y) > 0.36


def goal(rng) -> tuple:
    u = rng.uniform
    a = math.radians(rng.normal(0, 25) if u(0, 1) < 0.65 else u(-180, 180))
    d = u(1.6, 6.3)
    return float(np.clip(d * math.cos(a), -3.0, 6.9)), float(np.clip(d * math.sin(a), -3.7, 3.7))


def block(rng, x: float, y: float, reach: float = 3.2, far: float = 7.6) -> List:
    u = rng.uniform
    a, b = np.exp(u(math.log(0.06), math.log(reach))), np.exp(u(math.log(0.06), math.log(0.6)))
    w, h = (a, b) if u(0, 1) < 0.5 else (b, a)
    if u(0, 1) < 0.6:
        s = u(0.1, 1.0)
        cx, cy = x * s + rng.normal(0, 0.5), y * s + rng.normal(0, 0.5)
    else:
        cx, cy = u(min(0, x) - 1.0, max(0, x) + 1.0), u(min(0, y) - 1.8, max(0, y) + 1.8)
    top = u(0.5, 1.6) if u(0, 1) < 0.75 else u(0.16, 0.45)
    under, k = 0.0, u(0, 1)
    if k < 0.08:
        under = u(0.27, 0.5)
        top = under + u(0.04, 0.35)
    elif k < 0.13:
        under = u(0.92, 1.3)
        top = under + u(0.1, 0.8)
    lo = [float(np.clip(cx - w / 2, -3.5, far - 0.1)), float(np.clip(cy - h / 2, -4.5, 4.5))]
    hi = [float(np.clip(cx + w / 2, lo[0] + 0.05, far)), float(np.clip(cy + h / 2, lo[1] + 0.05, 4.6))]
    return wall(*lo, *hi, float(top), float(under))


def fill(rng, x: float, y: float, count: int, boxes: List, **kw) -> List:
    for _ in range(200):
        if count <= 0:
            break
        b = block(rng, x, y, **kw)
        if fits(*b, x, y):
            boxes.append(b)
            count -= 1
    return boxes


def blocks(rng) -> Dict:
    x, y = goal(rng)
    return scene(x, y, fill(rng, x, y, int(rng.integers(1, 12)), []))


def rooms(rng) -> Dict:
    """A rectangular room with one or two doors, entered or left, plus loose boxes."""
    u, t = rng.uniform, 0.12
    x, y = goal(rng)
    inside = u(0, 1) < 0.7
    cx, cy = (0.0, 0.0) if inside else (x, y)
    x0, x1 = cx - u(0.75, 2.2), cx + u(0.75, 2.4)
    y0, y1 = cy - u(0.62, 1.7), cy + u(0.62, 1.7)
    boxes, doors = [], rng.choice(4, int(rng.integers(1, 3)), replace=False)
    for k in range(4):
        level = [x0 - t, x1, y0 - t, y1][k]
        a, b = (y0 - t, y1 + t) if k < 2 else (x0 - t, x1 + t)
        cuts = [(a, b)]
        if k in doors:
            w = min(u(0.68, 1.3), b - a - 0.35)
            m = u(a + w / 2 + 0.15, b - w / 2 - 0.15)
            cuts = [(a, m - w / 2), (m + w / 2, b)]
        for p, q in cuts:
            boxes.append(wall(level, p, level + t, q, 1.4) if k < 2 else wall(p, level, q, level + t, 1.4))
    boxes = [b for b in boxes if b[1][0] > -3.55 and b[0][0] < 7.55]
    c = scene(x, y, fill(rng, x, y, int(rng.integers(0, 3)), boxes), limit=200)
    c["ok"] = all(fits(*b, x, y) for b in boxes)
    return c


def lead_off(rng, start: float) -> List:
    """Scripted opening (disturb.Drift): turn while walking, then straight on until 0.6 to 1.0 m before the first riser."""
    u = rng.uniform
    straight = max(2, round((start - u(0.6, 1.0) - 0.5) / 0.1))
    return [[0.5, 0.0, u(0.45, 0.6), 6], [0.6, 0.0, 0.0, straight]]


def platforms(rng) -> Dict:
    u = rng.uniform
    k = int(rng.integers(3))
    kind = ["step", "stairs", "slope"][k]
    size, count, run = [(u(0.07, 0.15), 1, 0.32), (u(0.07, 0.13), int(rng.integers(3, 6)), u(0.28, 0.34)), (u(7, 18), 1, u(1.1, 2.0))][k]
    slim = u(0, 1) < 0.6  # usual indoor stair width
    # Walls inside the 8 m depth range. With large rooms only, a narrow platform near walls was taken for a box.
    near = u(0, 1) < (0.6 if slim else 0.35)
    lead = u(0, 1) < (0.35 if slim else 0.12)  # approached from the side, see lead_off
    start = u(1.7, 2.6) if lead else u(0.8, 2.4) if near or u(0, 1) < 0.6 else u(2.4, 6.5)
    reach = start + (run if kind == "slope" else (count - 1) * run) + u(1.0, 3.6 if not near else 2.6)
    room = max(reach + 0.8, u(4.5, 8.0)) if near else 14.0
    t = profile(kind, start, u(0.95, 1.35) if slim else u(1.5, 3.1), size, count, run, finish=min(room + 0.2, 13.4))
    h, e, w = t["height"], t["top"], t["width"]
    x = float(reach)
    y = u(-1, 1) * max(0.0, w / 2 - 0.55)
    boxes = []
    for _ in range(int(rng.integers(0, 4)) if not slim else int(u(0, 1) < 0.25)):
        if x - 0.4 > e + 0.75:
            bx, by, a, b = u(e + 0.75, x - 0.4), u(-w / 2, w / 2), u(0.08, 0.5), np.exp(u(math.log(0.1), math.log(1.4)))
            q = wall(bx, max(by - b / 2, -w / 2), bx + a, min(by + b / 2, w / 2), h + u(0.18, 1.3), h)
            if fits(*q, x, y):
                boxes.append(q)
    foot = not lead and t["start"] > 1.5 and u(0, 1) < 0.35
    if foot:
        s = u(0.1, 0.4)
        boxes.append(wall(u(0.75, t["start"] - 0.6), u(-0.6, 0.2), t["start"] - 0.45, u(0.25, 0.7), s + 0.3))
        boxes = [b for b in boxes if fits(*b, x, y)]
    c = scene(x, y, boxes)
    c.update(terrain=t, goal_z=h, room=room)
    if lead:
        c.update(drift=lead_off(rng, start), limit=200)
    return c


def halls(rng) -> Dict:
    """Runs of 6 to 12.8 m: almost open, along a corridor, or through loose boxes."""
    u, mode = rng.uniform, int(rng.integers(3))
    x, y = u(6.0, 12.8), float(np.clip(rng.normal(0, 1.2), -3.5, 3.5))
    boxes, count = [], [int(rng.integers(0, 4)), int(rng.integers(0, 4)), int(rng.integers(3, 15))][mode]
    if mode == 1:
        left, right = u(0.45, 1.8), -u(0.45, 1.8)
        y = u(right + 0.4, left - 0.4) if left - right > 0.85 else (left + right) / 2
        a, b = u(-1.5, 1.5), u(5.0, 13.2)
        boxes = [wall(a, left, b, left + 0.12, 1.5), wall(a, right - 0.12, b, right, 1.5)]
    c = scene(x, y, fill(rng, x, y, count, boxes, far=13.4, reach=2.2), limit=200)
    c.update(room=14.0, clear=mode == 0, ok=all(fits(*b, x, y) for b in boxes))
    return c


def descents(rng) -> Dict:
    """Start on a platform and walk down steps or a slope."""
    u = rng.uniform
    k = int(rng.integers(3))
    kind = ["step", "stairs", "slope"][k]
    size, count, run = [(u(0.07, 0.15), 1, 0.32), (u(0.07, 0.13), int(rng.integers(3, 6)), u(0.28, 0.34)), (u(7, 18), 1, u(1.1, 2.0))][k]
    t = profile(kind, u(0.8, 4.5), u(0.95, 1.35) if u(0, 1) < 0.3 else u(1.5, 3.1), size, count, run, finish=13.4, down=True)
    e, w = t["top"], t["width"]
    x, y = e + u(1.0, 4.5), u(-1, 1) * w / 2
    room = max(x + 0.8, u(4.5, 8.0)) if u(0, 1) < 0.4 else 14.0  # walls inside the depth range, as for platforms
    boxes = []
    for _ in range(int(rng.integers(0, 4))):
        bx, by, a, b = u(e + 0.75, max(x, e + 0.8)), u(-1.5, 1.5), u(0.08, 0.5), np.exp(u(math.log(0.1), math.log(1.4)))
        q = wall(bx, by - b / 2, bx + a, by + b / 2, u(0.18, 1.3))
        if fits(*q, x, y):
            boxes.append(q)
    c = scene(x, y, boxes)
    c.update(terrain=t, goal_z=-t["height"], room=room)
    return c


def walkers(rng) -> Dict:
    """One or two boxes moving in random directions through the likely route."""
    u = rng.uniform
    x, y = goal(rng)
    far = u(0, 1) < 0.65  # long enough to meet the obstacle at full speed
    if far:
        x, y = u(5.0, 12.5), float(np.clip(rng.normal(0, 1.0), -3.0, 3.0))
    boxes = fill(rng, x, y, int(rng.integers(0, 4)), [], far=13.4 if far else 7.6)
    movers = []
    for _ in range(int(rng.integers(1, 3))):
        s, v, a, f = u(0.25, 0.55), u(0.2, 1.0), u(-math.pi, math.pi), u(0.3, 1.0)
        mx, my = x * f + rng.normal(0, 0.2), y * f + rng.normal(0, 0.2)
        back = u(1.0, 2.6)
        px, py = mx - back * math.cos(a), my - back * math.sin(a)
        b = wall(px - s / 2, py - s / 2, px + s / 2, py + s / 2, 1.7)
        if math.hypot(px, py) < 1.1 or abs(py) > 5.5 or not -4.5 < px < (13.0 if far else 7.4):
            continue
        late = max(0.0, math.hypot(mx, my) / (u(0.6, 1.4) if far else u(0.45, 1.0)) + u(-1.5, 1.5) - back / v)
        far = back + u(0.0, 3.0)
        rest = px + far * math.cos(a), py + far * math.sin(a)
        if math.hypot(rest[0] - x, rest[1] - y) < 0.9 or math.hypot(*rest) < 0.9:
            continue  # it would stop on the goal or on the start
        movers.append(dict(box=len(boxes), vel=[v * math.cos(a), v * math.sin(a)], delay=late, travel=far))
        boxes.append(b)
    c = scene(x, y, boxes)
    c.update(movers=movers, ok=bool(movers), room=14.0 if far else 7.4)
    return c


def fault(rng) -> Dict:
    u = rng.uniform
    dark = u(0, 1) < 0.45
    return dict(kind="mix", rate=u(0, 0.6) if u(0, 1) < 0.6 else 0.0, first=int(rng.integers(2, 20)), every=int(rng.integers(10, 30)), length=int(rng.integers(1, 6)) if dark else 0, late=u(0, 1) < 0.35)


MAKERS = dict(blocks=blocks, rooms=rooms, platforms=platforms, walkers=walkers, halls=halls, descents=descents)


def generate(seed: int, counts: Dict[str, int]) -> List[Dict]:
    rows = []
    for k, (name, make) in enumerate(MAKERS.items()):
        rng, kept = np.random.default_rng([seed, k]), 0
        while kept < counts.get(name, 0):
            c = make(rng)
            solid = dict(c, boxes=[b for j, b in enumerate(c["boxes"]) if j not in [m["box"] for m in c.get("movers", [])]])
            if not c.pop("ok", True) or not passable(solid):
                continue
            # Mostly keep scenes where walking straight at the goal would fail.
            if (name in ("blocks", "rooms") or (name == "halls" and not c.pop("clear"))) and not blocked(solid) and rng.uniform() > 0.12:
                continue
            c.update(family=name, kind=name, pair=kept, seed=int(rng.integers(1 << 30)), sign=1)
            if name in ("blocks", "rooms", "halls") and kept % 10 < 3:
                c["sensor"] = fault(rng)
            rows += [c, mirror(c)]
            kept += 1
    return rows


def old(seed: int, n: int) -> List[Dict]:
    """First-round families with fresh seeds, n landing scenes and matching shares."""
    from cases import closed, make
    from continue_cases import contacts, landings
    from landscape import terrain_set

    rows = landings(seed, n) + contacts(seed + 2, n // 2 // 2 * 2)
    rows += [dict(c, family="deadend", limit=220) for c in closed(seed + 1, n // 8)]
    rows += [dict(c, family=c["kind"]) for c in make(seed + 3, n // 16, ["open", "low", "chicane", "door", "turn", "passage"])]
    rows += [dict(c, family="stairs") for c in terrain_set(seed + 4, n // 4 // 2 * 2, "clean")]
    return [dict(dict(limit=100, goal_z=0.0), **c) for c in rows]


if __name__ == "__main__":
    want = {k: int(v) for k, v in (a.split("=") for a in sys.argv[3:])}
    out = generate(int(sys.argv[1]), want) + (old(int(sys.argv[1]) + 500, want["old"]) if want.get("old") else [])
    with open(sys.argv[2], "x") as f:
        json.dump(out, f)
    names = [c["family"] for c in out]
    print(len(out), {k: names.count(k) for k in dict.fromkeys(names)}, "max boxes", max(len(c["boxes"]) for c in out))
