"""Continuation scenes. Landing layouts cover passable and closed platforms."""

import copy
import math
from typing import Dict, List

import numpy as np

from cases import closed, make
from landscape import terrain_set

SEEDS = {"teach": 51001, "train": 52001, "train2": 53001, "train3": 54001, "train4": 55001, "train5": 57001, "dev": 61001, "blind": 71001, "blind2": 72001, "blind3": 73001}


def _goal(case: Dict, x: float, y: float) -> None:
    dist = math.hypot(x, y)
    case.update(
        targets=[[x, y]],
        angle=math.degrees(math.atan2(y, x)),
        dist=dist,
        reference_m=dist,
        room=max(case["room"], x + 0.95),
    )


def landings(seed: int, n: int) -> List[Dict]:
    """Mirror pairs. Every fourth pair is closed, every fourth has a deep landing."""
    rng = np.random.default_rng(seed + 9)
    rows = [copy.deepcopy(c) for c in terrain_set(seed, n, "clutter")]
    for left, right in zip(rows[::2], rows[1::2]):
        variant = left["pair"] % 4
        top, half = left["terrain"]["top"], left["terrain"]["width"] / 2
        front = min(top + rng.uniform(0.95, 1.5), 5.1)
        depth, rise = rng.uniform(0.2, 0.35), rng.uniform(0.37, 1.4)
        ahead, dy = rng.uniform(0.55, 1.0), rng.uniform(-0.12, 0.12)
        for case in (left, right):
            case["family"] = "landing"
            case["layout"] = ["random", "closed", "deep", "random"][variant]
            box = case["boxes"][-1]
            if variant == 1:
                h = case["terrain"]["height"]
                case["boxes"][-1] = [
                    [front, -half, h],
                    [front + depth, half, h + rise],
                ]
                _goal(case, front + depth + ahead, dy * case["sign"])
            elif variant == 2:
                x, y = case["targets"][0]
                _goal(case, min(max(x, box[1][0] + 0.5 + ahead * 0.5), 6.4), y)
    return rows


def contacts(seed: int, n: int) -> List[Dict]:
    """Head-on walls and low blocks, entered by an imposed forward push."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n // 2):
        x, off = rng.uniform(0.9, 1.5), rng.uniform(-0.05, 0.16)
        height = rng.uniform(0.19, 0.34) if i % 2 else 1.4
        goal, end = x + rng.uniform(1.6, 2.5), x + rng.uniform(0.2, 0.37)
        for side in (1, -1):
            y0, y1 = sorted([side * off, side * 1.55])
            rows.append(
                dict(
                    kind="low" if i % 2 else "wall",
                    family="contact",
                    kick=True,
                    pair=i,
                    group=3,
                    seed=seed + i,
                    room=6.0,
                    sign=side,
                    level=0,
                    angle=0.0,
                    dist=goal,
                    reference_m=goal,
                    targets=[[goal, 0.0]],
                    boxes=[[[x, y0, 0.0], [end, y1, height]]],
                )
            )
    return rows


def split(name: str, landing: int, dead: int, contact: int, flat: int) -> List[Dict]:
    seed = SEEDS[name]
    rows = landings(seed, landing) + contacts(seed + 2, contact)
    for c in closed(seed + 1, dead // 2):
        # Backing out along the travelled corridor and going around is the wanted escape.
        c.update(family="deadend", limit=220)
        rows.append(c)
    if flat:
        for c in make(seed + 3, flat, ["open", "low", "chicane", "door"]):
            c["family"] = c["kind"]
            rows.append(c)
    for c in rows:
        c.setdefault("limit", 100)
    return rows


def fingerprint(case: Dict) -> str:
    """Geometry key shared by a mirror pair."""
    boxes = [
        [round(v, 4) for v in (lo[0], hi[0], min(abs(lo[1]), abs(hi[1])), hi[2])]
        for lo, hi in case["boxes"]
    ]
    x, y = case["targets"][0]
    return str((round(x, 4), round(abs(y), 4), sorted(boxes)))
