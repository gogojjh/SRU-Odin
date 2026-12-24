"""Held-out layouts for the 1.5 m/s round. Frozen before training and never used to select a model.

usage: fast_ood.py SEED OUT.json PAIRS_PER_FAMILY
"""

import json
import sys
from typing import Dict, List

import numpy as np

from general_cases import blocked, passable, scene
from landscape import profile, wall
from ood_cases import mirror

LANE = 14.0


def lane(x: float, y: float, boxes: List, **kw) -> Dict:
    c = scene(x, y, boxes, limit=220)
    c.update(room=LANE, **kw)
    return c


def longwall(u) -> Dict:
    """A wide wall across the straight line after a long run."""
    d, x = u(5.0, 8.0), u(-0.5, 0.5)
    return lane(d + u(1.8, 3.5), u(-0.3, 0.3), [wall(d, x - u(0.6, 1.4), d + 0.15, x + u(0.6, 1.4), 1.4)])


def latebox(u) -> Dict:
    """One box in the walking lane of a long corridor."""
    h, d, s, y = u(1.05, 1.35), u(5.0, 8.5), u(0.35, 0.6), u(-0.25, 0.25)
    return lane(u(10.8, 12.5), 0.0, [wall(-1, h, 13, h + 0.12, 1.5), wall(-1, -h - 0.12, 13, -h, 1.5), wall(d, y - s / 2, d + s, y + s / 2, u(0.4, 1.5))])


def slalom(u) -> Dict:
    boxes, x, side = [], u(2.0, 2.8), 1
    while x < 9.5:
        s, y = u(0.15, 0.35), side * u(0.0, 0.3)
        boxes.append(wall(x, y - s / 2, x + s, y + s / 2, 1.5))
        x, side = x + u(1.6, 2.3), -side
    return lane(x + u(0.2, 0.9), 0.0, boxes)


def doorline(u) -> Dict:
    """Two full walls with offset doors."""
    boxes = []
    for d, m in ((u(3.2, 4.5), u(0.3, 1.3)), (u(6.8, 8.2), -u(0.3, 1.3))):
        w = u(0.85, 1.15)
        boxes += [wall(d, m + w / 2, d + 0.12, 6.5, 1.5), wall(d, -6.5, d + 0.12, m - w / 2, 1.5)]
    return lane(u(10.0, 12.0), u(-0.5, 0.5), boxes)


def crossing(u) -> Dict:
    """A person who crosses the lane far enough ahead to be visible."""
    d, v, s, y = u(4.5, 7.5), u(0.4, 0.9), 0.45, u(2.0, 3.0)
    c = lane(d + u(2.5, 4.0), 0.0, [wall(d, y - s / 2, d + s, y + s / 2, 1.7)])
    c["movers"] = [dict(box=0, vel=[0.0, -v], delay=max(0.0, d / 1.2 + u(-0.8, 0.8) - y / v), travel=2 * y)]
    return c


def endwall(u) -> Dict:
    """The goal lies close in front of a wall, so the run has to end in time."""
    x = u(7.0, 11.5)
    b = x + u(0.55, 0.8)
    return lane(x, u(-0.4, 0.4), [wall(b, -2.5, b + 0.15, 2.5, 1.5)])


def lowbar(u) -> Dict:
    d, y = u(4.5, 8.0), u(-0.25, 0.1)
    return lane(d + u(2.0, 3.5), 0.0, [wall(d, y, d + u(0.12, 0.4), y + u(1.0, 2.0), u(0.18, 0.32))])


def downrun(u) -> Dict:
    """A run on a platform that ends in stairs."""
    t = profile("stairs", u(4.6, 6.5), u(1.8, 3.0), u(0.09, 0.13), int(u(3, 6)), u(0.28, 0.33), finish=13.4, down=True)
    c = lane(t["top"] + u(1.3, 3.0), u(-0.5, 0.5), [])
    c.update(terrain=t, goal_z=-t["height"])
    return c


FAMILIES = (longwall, latebox, slalom, doorline, crossing, endwall, lowbar, downrun)

if __name__ == "__main__":
    rows, pairs = [], int(sys.argv[3])
    for k, make in enumerate(FAMILIES):
        rng, kept = np.random.default_rng([int(sys.argv[1]), k]), 0
        while kept < pairs:
            c = make(rng.uniform)
            if not passable(dict(c, boxes=[] if "movers" in c else c["boxes"])) or (make in (longwall, latebox, lowbar) and not blocked(c)):
                continue
            c.update(family="far_" + make.__name__, kind="far", pair=kept, seed=int(rng.integers(1 << 30)), sign=1)
            rows += [c, mirror(c)]
            kept += 1
    with open(sys.argv[2], "x") as f:
        json.dump(rows, f)
    print(len(rows), [m.__name__ for m in FAMILIES])
