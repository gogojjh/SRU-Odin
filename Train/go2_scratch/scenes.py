"""Random training scenes: the generators of go2_actor plus mazes, open floors and low clutter.

A scene holds solid boxes, optional stairs or ramps, moving boxes, a room and several start and goal pairs.
Everything is rasterised to a 5 cm floor map, so the simulator can test the footprint without physics.
"""

import math
import sys
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import dijkstra

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "go2_actor"))
from general_cases import descents, fill, fits, halls, platforms, rooms, blocks, scene, walkers  # noqa: E402
from landscape import parts, profile, wall  # noqa: E402

CELL, X0, Y0, NX, NY = 0.05, -4.0, -5.0, 360, 200
GX, GY = np.meshgrid(X0 + CELL * (np.arange(NX) + 0.5), Y0 + CELL * (np.arange(NY) + 0.5), indexing="ij")
STEP = 0.19  # metres, the highest edge the robot can walk over
HEADROOM = 0.8  # metres, a box starting higher than this does not block the robot
PAIRS = 6
COARSE = 2  # cells of the route map per floor map cell
MIX = dict(blocks=0.10, mazes=0.15, rooms=0.08, halls=0.08, open_floor=0.05, low_boxes=0.05, platforms=0.10, descents=0.04, walkers=0.08, pockets=0.04, poles=0.04, decks=0.15, sealed=0.04)


def mazes(rng: np.random.Generator) -> Dict:
    """Thin-wall maze with some walls removed. The start is the centre of a cell."""
    u = rng.uniform
    c, t = u(1.05, 2.0), u(0.08, 0.25)
    left, right, side = int(3.4 / c), int(12.5 / c), int(4.4 / c - 0.5)
    nx, ny = left + right + 1, 2 * side + 1
    east, north = np.ones((nx, ny), bool), np.ones((nx, ny), bool)
    seen, stack = np.zeros((nx, ny), bool), [(left, side)]
    seen[left, side] = True
    while stack:
        i, j = stack[-1]
        near = [(i + a, j + b) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)) if 0 <= i + a < nx and 0 <= j + b < ny and not seen[i + a, j + b]]
        if not near:
            stack.pop()
            continue
        a, b = near[rng.integers(len(near))]
        (east if a != i else north)[min(a, i), min(b, j)] = False
        seen[a, b] = True
        stack.append((a, b))
    loose = u(0.05, 0.75)
    east &= rng.random((nx, ny)) > loose
    north &= rng.random((nx, ny)) > loose
    h, boxes = u(0.9, 3.4), []
    x = lambda i: (i - left) * c
    y = lambda j: (j - side) * c
    for i in range(nx - 1):
        for j in range(ny):
            if east[i, j]:
                boxes.append(wall(x(i) + c / 2 - t / 2, y(j) - c / 2 - t / 2, x(i) + c / 2 + t / 2, y(j) + c / 2 + t / 2, h))
    for i in range(nx):
        for j in range(ny - 1):
            if north[i, j]:
                boxes.append(wall(x(i) - c / 2 - t / 2, y(j) + c / 2 - t / 2, x(i) + c / 2 + t / 2, y(j) + c / 2 + t / 2, h))
    out = [wall(x(0) - c / 2 - t, y(0) - c / 2 - t, x(0) - c / 2, y(ny - 1) + c / 2 + t, h), wall(x(nx - 1) + c / 2, y(0) - c / 2 - t, x(nx - 1) + c / 2 + t, y(ny - 1) + c / 2 + t, h)]
    out += [wall(x(0) - c / 2 - t, s, x(nx - 1) + c / 2 + t, s + t, h) for s in (y(0) - c / 2 - t, y(ny - 1) + c / 2)]
    i, j = int(rng.integers(nx)), int(rng.integers(ny))
    s = scene(x(i), y(j), boxes + out)
    s.update(room=14.0, area=(x(0), x(nx - 1), y(0), y(ny - 1)))
    return s


def open_floor(rng: np.random.Generator) -> Dict:
    """Nothing in the way: an empty room, or a wide and long corridor."""
    u = rng.uniform
    a, d = u(-math.pi, math.pi), u(1.5, 12.0)
    x, y = float(np.clip(d * math.cos(a), -3.2, 12.8)), float(np.clip(d * math.sin(a), -4.2, 4.2))
    boxes = []
    if u(0, 1) < 0.4:
        w = u(0.8, 2.5)
        y = float(np.clip(y, -w + 0.45, w - 0.45))
        boxes = [wall(-3.9, w, 13.9, w + 0.15, 3.4), wall(-3.9, -w - 0.15, 13.9, -w, 3.4)]
    c = scene(x, y, boxes)
    c.update(room=max(5.0, x + 1.0, u(5.0, 14.0)), open=True)
    return c


def low_boxes(rng: np.random.Generator) -> Dict:
    """Cartons, kerbs and flat furniture below the camera."""
    u = rng.uniform
    x, y = u(2.0, 7.0), float(np.clip(rng.normal(0, 0.8), -2.5, 2.5))
    boxes = fill(rng, x, y, int(rng.integers(2, 11)), [], reach=1.6)
    for b in boxes:
        b[0][2], b[1][2] = 0.0, float(u(0.2, 0.45))
    return scene(x, y, boxes)


def pockets(rng: np.random.Generator) -> Dict:
    """The robot starts inside a niche that is open behind it and has to back out or turn round."""
    u, t = rng.uniform, 0.12
    w, front, back, h = u(0.33, 0.95), u(0.55, 1.8), u(0.3, 2.2), u(0.4, 2.6)
    boxes = [wall(front, -w - t, front + t, w + t, h), wall(-back, w, front, w + t, h), wall(-back, -w - t, front, -w, h)]
    a = u(-1.2, 1.2) if u(0, 1) < 0.75 else u(-math.pi, math.pi)
    d = u(2.0, 6.0)
    x, y = float(np.clip(d * math.cos(a), -3.2, 12.0)), float(np.clip(d * math.sin(a), -4.2, 4.2))
    c = scene(x, y, fill(rng, x, y, int(rng.integers(0, 4)), boxes))
    c.update(first=True, ok=abs(y) > w + t + 0.4 or x > front + t + 0.45 or x < -back - 0.45)
    return c


def poles(rng: np.random.Generator) -> Dict:
    """Thin uprights: chair and table legs, stands, posts."""
    u = rng.uniform
    x, y = u(2.5, 9.0), float(np.clip(rng.normal(0, 1.0), -2.5, 2.5))
    boxes = []
    for _ in range(int(rng.integers(6, 26))):
        s, px, py = u(0.025, 0.09), u(0.6, x + 0.5), u(-2.6, 2.6)
        if min(math.hypot(px, py), math.hypot(px - x, py - y)) > 0.55:
            boxes.append(wall(px - s / 2, py - s / 2, px + s / 2, py + s / 2, u(0.35, 2.0)))
    c = scene(x, y, boxes)
    c["room"] = 14.0 if x > 7 else 7.4
    return c


def decks(rng: np.random.Generator) -> Dict:
    """Stairs or a ramp to a platform that carries boxes, rails or a pillar between the top step and the goal."""
    u = rng.uniform
    kind = ["step", "stairs", "stairs", "slope"][int(rng.integers(4))]
    size, count, run = dict(step=(u(0.07, 0.15), 1, 0.32), stairs=(u(0.07, 0.14), int(rng.integers(3, 7)), u(0.28, 0.35)), slope=(u(7, 18), 1, u(1.1, 2.0)))[kind]
    room = u(6.0, 9.5)
    t = profile(kind, u(0.8, 2.4), u(1.3, 3.2), size, count, run, finish=min(room + 0.2, 13.4))
    h, e, w = t["height"], t["top"], t["width"]
    x = float(min(e + u(1.9, 4.5), room - 0.6))
    y = float(u(-1, 1) * max(0.0, w / 2 - 0.5))
    boxes = []
    for _ in range(int(rng.integers(1, 6))):
        a, b = u(0.08, 0.5), np.exp(u(math.log(0.08), math.log(0.75 * w)))
        bx, by = u(e + 0.55, x + 0.6), u(-w / 2, w / 2)
        q = wall(bx, max(by - b / 2, -w / 2), bx + a, min(by + b / 2, w / 2), h + u(0.15, 1.4), h)
        if fits(*q, x, y):
            boxes.append(q)
    if u(0, 1) < 0.45:  # one block right in front of the goal, passable on at least one side
        a, b, back = u(0.15, 0.4), u(0.25, max(0.3, w - 1.0)), u(0.26, 0.6)
        by = float(np.clip(y + rng.normal(0, 0.2), -w / 2 + b / 2, w / 2 - b / 2))
        if x - back - a > e + 0.45:
            boxes = [q for q in boxes if q[0][0] > x + 0.2]
            boxes.append(wall(x - back - a, by - b / 2, x - back, by + b / 2, h + u(0.3, 1.5), h))
    if u(0, 1) < 0.4:  # walls on both sides, standing on the lower floor
        for side in (-1, 1):
            near, far, thick = u(0.2, t["start"] + 0.3), x + u(-0.2, 0.7), 0.08
            edge = side * (w / 2 + (0 if side > 0 else thick))
            boxes.append(wall(near, edge, far, edge + thick, u(h + 0.6, h + 1.8)))
    elif u(0, 1) < 0.25:  # parapets
        boxes += [wall(e + 0.3, s * w / 2 - (0.06 if s > 0 else 0), min(x + 1.0, t["finish"]), s * w / 2 + (0 if s > 0 else 0.06), h + u(0.4, 1.0), h) for s in (-1, 1)]
    c = scene(x, y, boxes)
    c.update(terrain=t, goal_z=h, room=room, ok=bool(boxes))
    return c


def sealed(rng: np.random.Generator) -> Dict:
    """The goal cannot be reached. The robot should end up standing free of the walls."""
    u, t = rng.uniform, 0.15
    r, x0, h = 7.4, u(0.9, 3.0), u(0.8, 3.0)
    c = scene(x0 + u(0.8, 3.0), u(-1.0, 1.0), [wall(x0, -r, x0 + t, r, h)])
    if u(0, 1) < 0.5:
        c = decks(rng)
        top, w = c["terrain"]["height"], c["terrain"]["width"]
        at = u(c["terrain"]["top"] + 0.7, max(c["terrain"]["top"] + 0.8, c["targets"][0][0] - 0.5))
        c["boxes"].append(wall(at, -w / 2, at + t, w / 2, top + h, top))
    c.update(closed=True, first=True, ok=True)
    return c


def routes(z: np.ndarray, clear: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """(pairs, nx, ny) walking distance to each goal, longer close to walls. Used for the reward only."""
    free, room = clear[1::COARSE, 1::COARSE] > 0.22, clear[1::COARSE, 1::COARSE]
    nx, ny = free.shape
    number = np.arange(nx * ny).reshape(nx, ny)
    price = 1 + 2.5 * np.clip(0.45 - room, 0, 0.25) / 0.25
    a, b, w = [], [], []
    for i, j in ((1, 0), (0, 1), (1, 1), (1, -1)):
        p = (slice(0, nx - i), slice(0, ny - j) if j >= 0 else slice(1, ny))
        q = (slice(i, nx), slice(j, ny) if j >= 0 else slice(0, ny - 1))
        on = free[p] & free[q]
        a.append(number[p][on]), b.append(number[q][on])
        w.append((CELL * COARSE * math.hypot(i, j) * (price[p] + price[q]) / 2)[on])
    graph = sparse.csr_matrix((np.concatenate(w), (np.concatenate(a), np.concatenate(b))), (nx * ny, nx * ny))
    near = ndimage.distance_transform_edt(~free, return_indices=True)
    snap = number[tuple(near[1])]
    goal = [snap[min(max(int((g[3] - X0) / CELL / COARSE), 0), nx - 1), min(max(int((g[4] - Y0) / CELL / COARSE), 0), ny - 1)] for g in rows]
    d = dijkstra(graph, directed=False, indices=goal)
    d = np.where(np.isfinite(d), d, 40.0).reshape(-1, nx * ny)
    return (d[:, snap.ravel()].reshape(-1, nx, ny) + near[0] * CELL * COARSE).astype(np.float16)


MAKERS: Dict[str, Callable] = dict(blocks=blocks, mazes=mazes, rooms=rooms, halls=halls, open_floor=open_floor, low_boxes=low_boxes, platforms=platforms, descents=descents, walkers=walkers, pockets=pockets, poles=poles, decks=decks, sealed=sealed)


def floor_map(c: Dict) -> np.ndarray:
    """Height of the walkable surface, metres above the lower floor."""
    z = np.zeros_like(GX)
    t = c.get("terrain")
    if not t:
        return z
    for centre, dims, pitch in parts(t):
        if pitch == 0.0:
            inside = (abs(GX - centre[0]) <= dims[0] / 2) & (abs(GY) <= t["width"] / 2)
            z = np.where(inside, np.maximum(z, centre[2] + dims[2] / 2), z)
        else:
            along = (GX - t["start"]) * math.tan(t["theta"])
            inside = (GX >= t["start"]) & (GX <= t["top"]) & (abs(GY) <= t["width"] / 2)
            z = np.where(inside, np.maximum(z, t["height"] - along if t.get("down") else along), z)
    return z


def rasterise(c: Dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return floor height, top of what stands on it, and flags (1 obstacle, 2 edge too high to step over)."""
    z = floor_map(c)
    top, solid = z.copy(), np.zeros_like(GX, bool)
    moving = {m["box"] for m in c.get("movers", [])}
    for k, (lo, hi) in enumerate(c["boxes"]):
        if k in moving:
            continue
        inside = (GX >= lo[0] - CELL / 2) & (GX <= hi[0] + CELL / 2) & (GY >= lo[1] - CELL / 2) & (GY <= hi[1] + CELL / 2)
        if lo[2] < HEADROOM or c.get("terrain"):
            solid |= inside
            top = np.where(inside, np.maximum(top, hi[2]), top)
    edge = np.zeros_like(solid)
    for axis, shift in ((0, 1), (0, -1), (1, 1), (1, -1)):
        drop = z - np.roll(z, shift, axis)
        drop[(0 if shift == 1 else -1,) if axis == 0 else (slice(None), 0 if shift == 1 else -1)] = 0
        edge |= drop > STEP
    return z, top, solid | (edge.astype(np.uint8) << 1)


def pairs(rng: np.random.Generator, c: Dict, z: np.ndarray, flags: np.ndarray, count: int = PAIRS) -> Tuple[np.ndarray, np.ndarray]:
    """(count, 8) start xyz, goal xyz, start yaw, direct distance; and the clearance map."""
    blocked = flags > 0
    low = np.zeros_like(blocked)
    for axis, shift in ((0, 1), (0, -1), (1, 1), (1, -1)):  # both sides of a high edge
        low |= np.roll(blocked & (flags == 2), shift, axis)
    room = c["room"]
    outside = (abs(GX) > room) | (abs(GY) > min(room, 4.95))
    if "area" in c:
        x0, x1, y0, y1 = c["area"]
        outside |= (GX < x0) | (GX > x1) | (GY < y0) | (GY > y1)
    clear = ndimage.distance_transform_edt(~(blocked | low | outside)) * CELL
    area = ndimage.label(clear > 0.24)[0]
    starts, goals = np.argwhere(clear > 0.45), np.argwhere(clear > 0.38)
    at = lambda q: (X0 + CELL * (q[0] + 0.5), Y0 + CELL * (q[1] + 0.5))
    cell = lambda x, y: (min(max(int((x - X0) / CELL), 0), NX - 1), min(max(int((y - Y0) / CELL), 0), NY - 1))
    rows = []
    a, b = cell(0, 0), cell(*c["targets"][0])
    if area[a] and (area[a] == area[b] or c.get("closed")):
        rows.append((0.0, 0.0, z[a], *c["targets"][0], z[b], 0.0))
    if len(starts) and len(goals):
        easy = 0
        for _ in range(0 if c.get("movers") or c.get("first") else 400):
            if len(rows) >= count:
                break
            a, b = tuple(starts[rng.integers(len(starts))]), tuple(goals[rng.integers(len(goals))])
            p, q = at(a), at(b)
            d = math.hypot(p[0] - q[0], p[1] - q[1])
            if area[a] == area[b] and 1.2 < d < 14.0:
                line = np.linspace(0, 1, 2 + int(d / 0.1))
                way = clear[((p[0] + (q[0] - p[0]) * line - X0) / CELL).astype(int), ((p[1] + (q[1] - p[1]) * line - Y0) / CELL).astype(int)]
                # Most routes are obstructed, or change level when there are stairs.
                hard = abs(z[a] - z[b]) > 0.05 if c.get("terrain") else way.min() < 0.3
                if not hard and "open" not in c:
                    if easy >= 1:
                        continue
                    easy += 1
                yaw = rng.uniform(-math.pi, math.pi) if rng.random() < 0.6 else math.atan2(q[1] - p[1], q[0] - p[0]) + rng.normal(0, 0.4)
                rows.append((*p, z[a], *q, z[b], yaw))
    if not rows:
        return np.zeros((0, 8), np.float32), clear
    rows = [rows[k % len(rows)] for k in range(count)]
    return np.array([(*r, math.hypot(r[3] - r[0], r[4] - r[1])) for r in rows], np.float32), clear


def triangles(lo, hi, pitch: float = 0.0, centre=None) -> np.ndarray:
    """Twelve triangles (36, 3) of a box, optionally turned about the y axis through its centre."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    v = np.array([[(lo, hi)[(k >> a) & 1][a] for a in range(3)] for k in range(8)])
    if pitch:
        m, c, s = (lo + hi) / 2, math.cos(pitch), math.sin(pitch)
        v = (v - m) @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T + m
    quads = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
    return v[[k for a, b, c_, d in quads for k in (a, b, c_, a, c_, d)]]


def mesh(rng: np.random.Generator, c: Dict) -> np.ndarray:
    """Triangle soup (n*3, 3) of everything the camera sees and that does not move."""
    u, room = rng.uniform, c["room"]
    moving = {m["box"] for m in c.get("movers", [])}
    out = [triangles(lo, hi) for k, (lo, hi) in enumerate(c["boxes"]) if k not in moving]
    for centre, dims, pitch in parts(c["terrain"]) if c.get("terrain") else []:
        half = np.array(dims) / 2
        out.append(triangles(np.array(centre) - half, np.array(centre) + half, pitch))
    r = room
    out += [triangles((-r - 0.1, -r - 0.1, -0.1), (r + 0.1, r + 0.1, 0.0))]
    out += [triangles((s * r - (0.1 if s < 0 else 0), -r, 0), (s * r + (0.1 if s > 0 else 0), r, 5)) for s in (-1, 1)]
    out += [triangles((-r, s * r - (0.1 if s < 0 else 0), 0), (r, s * r + (0.1 if s > 0 else 0), 5)) for s in (-1, 1)]
    if u(0, 1) < 0.75:
        top = max(u(2.2, 4.5), (c["terrain"]["height"] if c.get("terrain") else 0) + 1.9)
        out.append(triangles((-r, -r, top), (r, r, top + 0.1)))
        if u(0, 1) < 0.6:  # beams, pipes and lamps
            for _ in range(int(rng.integers(2, 9))):
                w, h, s, long = u(0.05, 0.5), u(0.04, 0.4), u(-4, 13), u(0.6, 2 * r)
                a, b = (s, u(-5, 5)) if u(0, 1) < 0.5 else (u(-4, 13), s - 4)
                lo, hi = (a, b - long / 2, top - h), (a + w, b + long / 2, top)
                if u(0, 1) < 0.5:
                    lo, hi = (a - long / 2, b, top - h), (a + long / 2, b + w, top)
                if top - h > 1.75:
                    out.append(triangles(lo, hi))
    return np.concatenate(out).astype(np.float32)


def flip(c: Dict) -> Dict:
    """Mirror a scene about the x axis."""
    boxes = [[[lo[0], -hi[1], lo[2]], [hi[0], -lo[1], hi[2]]] for lo, hi in c["boxes"]]
    movers = [dict(m, vel=[m["vel"][0], -m["vel"][1]]) for m in c.get("movers", [])]
    return dict(c, boxes=boxes, movers=movers, targets=[[c["targets"][0][0], -c["targets"][0][1]]])


def build(args: Tuple[int, int]) -> List[Dict]:
    """Make `count` scenes from one seed. Runs in worker processes."""
    seed, count = args
    rng, out = np.random.default_rng(seed), []
    names, share = list(MIX), np.array(list(MIX.values()))
    while len(out) < count:
        name = names[rng.choice(len(names), p=share / share.sum())]
        c = MAKERS[name](rng)
        if not c.pop("ok", True):
            continue
        if rng.random() < 0.5:
            c = flip(c)
        z, top, flags = rasterise(c)
        p, clear = pairs(rng, c, z, flags)
        if len(p) == 0:
            continue
        movers = np.zeros((2, 11), np.float32)  # lo xyz, hi xyz, velocity xy, delay, travel, on
        for k, m in enumerate(c.get("movers", [])[:2]):
            lo, hi = c["boxes"][m["box"]]
            movers[k] = (*lo, *hi, *m["vel"], m["delay"], m["travel"], 1)
        out.append(dict(kind=names.index(name), route=routes(z, clear, p), room=c["room"], pairs=p, movers=movers, tri=mesh(rng, c), z=z.astype(np.float16), top=top.astype(np.float16), flags=flags.astype(np.uint8)))
    return out


if __name__ == "__main__":
    import time

    t = time.time()
    rows = build((1, 60))
    print(len(rows), "scenes", round(time.time() - t, 1), "s, triangles", np.mean([len(r["tri"]) / 3 for r in rows]), "kinds", np.bincount([r["kind"] for r in rows]), "blocked share", np.mean([(r["flags"] > 0).mean() for r in rows]))
