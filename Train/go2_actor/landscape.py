"""Consistent solid geometry for contact, Odin ray tests and videos. SI units."""

import math

import numpy as np


def profile(kind, start, width, size, count=1, run=0.31, finish=6.9, down=False, **_):
    assert kind in ("step", "stairs", "slope")
    if kind == "slope":
        length = float(run)
        theta = math.radians(size)
        height = length * math.tan(theta)
        end = start + length
    else:
        assert count >= 1 and ((kind == "step") == (count == 1))
        theta = 0.0
        end = start + (count - 1) * run
        height = size * count
    assert finish - end > 1.0 and finish < 13.6
    return {
        "kind": kind,
        "down": down,
        "start": start,
        "width": width,
        "size": size,
        "count": int(count),
        "run": run,
        "finish": finish,
        "theta": theta,
        "top": end,
        "height": height,
    }


def parts(t):
    """Each solid is center, full dimensions and right-handed pitch around Y."""
    s, w, h, e, f = t["start"], t["width"], t["height"], t["top"], t["finish"]
    if t.get("down"):
        # The robot starts on the platform and walks down to the floor at `top`.
        yield ([(s - 3.9) / 2.0, 0.0, h * 0.5], [s + 3.9, w, h], 0.0)
        if t["kind"] == "slope":
            a, thick = t["theta"], 0.12
            yield (
                [(s + e - thick * math.sin(a)) / 2, 0.0, (h - thick * math.cos(a)) / 2],
                [(e - s) / math.cos(a), w, thick],
                a,
            )
        else:
            for j in range(t["count"] - 1):
                z = (t["count"] - 1 - j) * t["size"]
                yield ([s + (j + 0.5) * t["run"], 0.0, z * 0.5], [t["run"], w, z], 0.0)
        return
    if t["kind"] == "slope":
        a = t["theta"]
        thick = 0.12
        yield (
            [(s + e + thick * math.sin(a)) / 2, 0.0, (h - thick * math.cos(a)) / 2],
            [(e - s) / math.cos(a), w, thick],
            -a,
        )
    else:
        for j in range(t["count"] - 1):
            z = (j + 1) * t["size"]
            yield ([s + (j + 0.5) * t["run"], 0.0, z * 0.5], [t["run"], w, z], 0.0)
    yield ([(e + f) / 2.0, 0.0, h * 0.5], [f - e, w, h], 0.0)


def wall(x, y, xx, yy, h, base=0.0):
    return [[float(x), float(y), float(base)], [float(xx), float(yy), float(h)]]


def reflect(boxes):
    return [[[lo[0], -hi[1], lo[2]], [hi[0], -lo[1], hi[2]]] for lo, hi in boxes]


def terrain_set(seed, n, mode="clean"):
    rng = np.random.default_rng(seed)
    assert n % 2 == 0
    uniform = rng.uniform
    for k in range(n // 2):
        kind = ["step", "stairs", "slope"][k % 3]
        r = k // 3
        flag = r % 2
        challenge = mode in ("steep", "edge")
        narrow = mode in ("side", "edge", "clutter")
        stress = mode in ("rough", "edge")
        s = uniform(0.85, 1.9) if not challenge else uniform(0.75, 1.85)
        width = uniform(2.3, 4.5) if not narrow else uniform(1.32, 2.15)
        count = int(rng.choice([3, 4, 5, 6, 7, 8])) if kind == "stairs" else 1
        if kind == "slope":
            size = uniform(5.0, 18.0) if not challenge else uniform(18.0, 27.0)
            run = uniform(1.1, 2.45)
        elif kind == "step":
            size = uniform(0.075, 0.16) if not challenge else uniform(0.16, 0.20)
            run = 0.32
        else:
            size = uniform(0.075, 0.14) if not challenge else uniform(0.14, 0.19)
            run = uniform(0.28, 0.36)
        t = profile(kind, s, width, size, count, run)
        x = t["top"] + uniform(0.98, 1.65)
        room = uniform(max(4.0, x + 0.95), 8.5)
        ceiling = uniform(3.05, 4.75)
        dy = 0.0 if (r // 2) % 3 == 0 else uniform(0.04, min(0.285, x * 0.124))
        if narrow:
            dy *= 0.68
        if mode == "oblique":
            dy = uniform(0.25, 0.46) * min(x, 2.6)
        z = t["height"] * flag
        drop = lag = act_lag = stale = v_bias = w_bias = 0.0
        event = 0
        if stress:
            drop = uniform(0.015, 0.09)
            lag = int(rng.choice([0, 0, 1]))
            stale = int(rng.integers(0, 3))
            event = int(rng.integers(4, 15))
            act_lag = uniform(0.05, 0.32)
            v_bias = uniform(-0.012, 0.012)
            w_bias = uniform(-0.01, 0.01)
            if flag:
                z += uniform(-0.06, 0.06)
        boxes = []
        if narrow:
            w = width * 0.5
            for y0, y1 in [(-w - 0.075, -w), (w, w + 0.075)]:
                boxes.append(
                    wall(
                        s - uniform(0.0, 0.75),
                        y0,
                        x + uniform(0.2, 0.6),
                        y1,
                        t["height"] + uniform(0.7, 1.6),
                    )
                )
        if mode == "clutter":
            bx = uniform(t["top"] + 0.33, x - 0.32)
            boxes.append(
                wall(
                    bx,
                    -0.17,
                    bx + 0.26,
                    0.3,
                    t["height"] + uniform(0.37, 1.45),
                    t["height"],
                )
            )
        seed_i = int(rng.integers(1 << 30))
        d = math.hypot(x, dy)
        for sign in [1, -1]:
            yield {
                "terrain": t,
                "boxes": boxes if sign > 0 else reflect(boxes),
                "room": room,
                "ceiling": ceiling,
                "goal_z": z,
                "targets": [[x, dy * sign]],
                "angle": math.degrees(math.atan2(dy * sign, x)),
                "dist": d,
                "reference_m": d,
                "seed": seed_i,
                "group": 5 if stress else 0,
                "kind": kind,
                "sign": sign,
                "profile": mode,
                "pair": k,
                "drop": drop,
                "lag": lag,
                "stale": stale,
                "event": event,
                "act_lag": act_lag,
                "v_bias": sign * v_bias,
                "w_bias": sign * w_bias,
                "height_hint": flag,
                "limit": 100,
            }
