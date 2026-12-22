import math
import random


def make(seed, n, groups):
    r = random.Random(seed)
    u = r.uniform

    def box(x, y, X, Y, h=1.45):
        return [[x, y, 0.0], [X, Y, h]]

    for kind in groups:
        for j in range(n):
            start = u(0.98, 1.31)
            end = start + u(0.21, 0.35)
            mid = end + u(0.84, 1.31)
            far = mid + u(0.22, 0.38)
            gx = far + u(0.53, 1.16)
            gy = 0.0
            w = u(0.46, 0.63)
            boxes = []
            a = b = 0.0
            opts = {}
            if kind == "chicane":
                z = u(-0.04, 0.12)
                a = z + 0.495
                b = -a
                boxes = [box(start, -2, end, z), box(mid, -z, far, 2)]
            if kind == "low":
                z = u(0.13, 0.30)
                a = 0.49 - z
                b = -a
                boxes = [
                    box(start, -1.14, end, -z, u(0.18, 0.34)),
                    box(mid, z, far, 1, u(0.23, 0.43)),
                ]
            if kind == "door":
                gy = u(0.32, 0.67)
                a = b = gy
                boxes = [
                    box(start, -2, end, gy - w),
                    box(start, gy + w, end, 2),
                    box(mid, gy + 0.46, gx + 0.3, 2),
                ]
            if kind == "turn":
                theta = math.radians(u(40, 113))
                dist = u(1.65, 3.1)
                gx = dist * math.cos(theta)
                gy = dist * math.sin(theta)
            if kind == "passage":
                boxes = [box(-0.46, -1.75, gx + 0.2, -w)] + [
                    box(0.44 + i * 0.78, w, 0.72 + i * 0.78, 1.6, u(0.7, 1.6))
                    for i in range(4)
                ]
            if kind == "open":
                gx = u(1.25, 4.2)
            if kind == "sensor":
                boxes = [box(-0.45, w, gx + 0.3, 1.5), box(-0.45, -1.5, gx + 0.3, -w)]
                opts = {
                    "drop": u(0.12, 0.23),
                    "lag": 1,
                    "stale": 2,
                    "event": r.randint(5, 14),
                    "act_lag": u(0.22, 0.39),
                    "v_bias": u(0.016, 0.029),
                    "w_bias": u(-0.022, -0.011),
                }
            rs = r.randrange(10**9)
            for sign in (1, -1):
                extra = {
                    k: val * sign if k.endswith("bias") else val
                    for k, val in opts.items()
                }
                yield dict(
                    kind=kind,
                    pair=j,
                    group=5 if opts else 3,
                    seed=rs,
                    room=6.0,
                    sign=sign,
                    level=0,
                    angle=math.degrees(math.atan2(sign * gy, gx)),
                    dist=math.hypot(gx, gy),
                    reference_m=math.hypot(gx, gy),
                    targets=[[gx, sign * gy]],
                    boxes=boxes
                    if sign == 1
                    else [[[l[0], -h[1], 0.0], [h[0], -l[1], h[2]]] for l, h in boxes],
                    guide=[start, end, mid, far, sign * a, sign * b],
                    **extra,
                )


def wide(seed, n, groups):
    r = random.Random(seed)
    u = r.uniform

    def box(x, y, X, Y, h=1.45):
        return [[x, y, 0.0], [X, Y, h]]

    for kind in groups:
        for j in range(n):
            start = u(0.98, 1.31)
            end = start + u(0.21, 0.35)
            mid = end + u(0.95, 1.32)
            far = mid + u(0.22, 0.38)
            gx = far + u(0.84, 1.22)
            gy = 0.0
            w = u(0.46, 0.63)
            boxes = []
            a = b = 0.0
            opts = {}
            if kind == "chicane":
                z = u(-0.04, 0.12)
                a = z + 0.42
                b = -a
                boxes = [box(start, -2, end, z), box(mid, -z, far, 2)]
            if kind == "low":
                z = u(0.13, 0.30)
                a = 0.42 - z
                b = -a
                boxes = [
                    box(start, -1, end, -z, u(0.18, 0.34)),
                    box(mid, z, far, 1, u(0.23, 0.43)),
                ]
            if kind == "door":
                gy = u(0.32, 0.67)
                a = b = gy
                boxes = [
                    box(start, -2, end, gy - w),
                    box(start, gy + w, end, 2),
                    box(mid, gy + 0.46, gx + 0.3, 2),
                ]
            if kind == "turn":
                theta = math.radians(u(40, 113))
                dist = u(1.65, 3.1)
                gx = dist * math.cos(theta)
                gy = dist * math.sin(theta)
            if kind == "passage":
                boxes = [box(-0.46, -1.75, gx + 0.2, -w)] + [
                    box(0.44 + i * 0.78, w, 0.72 + i * 0.78, 1.6, u(0.7, 1.6))
                    for i in range(4)
                ]
            if kind == "open":
                gx = u(1.25, 4.2)
            if kind == "sensor":
                boxes = [box(-0.45, w, gx + 0.3, 1.5), box(-0.45, -1.5, gx + 0.3, -w)]
                opts = {
                    "drop": u(0.12, 0.23),
                    "lag": 1,
                    "stale": 2,
                    "event": r.randint(5, 14),
                    "act_lag": u(0.22, 0.39),
                    "v_bias": u(0.016, 0.029),
                    "w_bias": u(-0.022, -0.011),
                }
            rs = r.randrange(10**9)
            for sign in (1, -1):
                extra = {
                    k: val * sign if k.endswith("bias") else val
                    for k, val in opts.items()
                }
                yield dict(
                    kind=kind,
                    pair=j,
                    group=5 if opts else 3,
                    seed=rs,
                    room=6.0,
                    sign=sign,
                    level=0,
                    angle=math.degrees(math.atan2(sign * gy, gx)),
                    dist=math.hypot(gx, gy),
                    reference_m=math.hypot(gx, gy),
                    targets=[[gx, sign * gy]],
                    boxes=boxes
                    if sign == 1
                    else [[[l[0], -h[1], 0.0], [h[0], -l[1], h[2]]] for l, h in boxes],
                    guide=[start, end, mid, far, sign * a, sign * b],
                    **extra,
                )


def closed(seed, n):
    r = random.Random(seed)
    for k, c in enumerate(wide(seed, n, ["open"])):
        x = r.uniform(1.24, 2.55)
        w = r.uniform(0.38, 0.66)
        dy = r.uniform(-0.09, 0.09)
        g = x + r.uniform(0.8, 1.9)
        c.update(
            kind="deadend",
            targets=[[g, 0.0]],
            dist=g,
            reference_m=g,
            boxes=[
                [[-0.4, -1.2, 0.0], [x, -w + dy, 1.4]],
                [[-0.4, w + dy, 0.0], [x, 1.2, 1.4]],
                [[x, -1.2, 0.0], [x + 0.25, 1.2, 1.4]],
            ],
        )
        yield c
