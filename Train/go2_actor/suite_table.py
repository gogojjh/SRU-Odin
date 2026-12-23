"""Final tables for ood_eval outputs. usage: suite_table.py DIR NAME [NAME ...]"""
import json
import math
import sys
from pathlib import Path

ID = "landing contact deadend open low chicane door turn passage stairs".split()
GEN = "blocks rooms platforms walkers".split()


def good(r: dict) -> bool:
    if r["fall"]:
        return False
    if r.get("kick"):
        return r["arrived"]
    return not r["hit"] and (r["arrived"] or (not r["open"] and r["still"]))


def sign(a: int, b: int) -> float:
    n, k = a + b, min(a, b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0


def main() -> None:
    d, names = Path(sys.argv[1]), sys.argv[2:]
    R = {n: json.loads((d / f"{n}.json").read_text()) for n in names if (d / f"{n}.json").exists()}
    first = next(iter(R.values()))
    fams = list(dict.fromkeys(r["family"] for r in first))
    print("| | " + " | ".join(R) + " |")

    def row(tag, value):
        print(f"| {tag} | " + " | ".join(str(value(q)) for q in R.values()) + " |")

    for f in fams:
        n = sum(r["family"] == f for r in first)
        row(f"{f} /{n}", lambda q: sum(good(r) for r in q if r["family"] == f))
    for tag, group in (("ID", ID), ("GEN", GEN), ("ALL", fams)):
        n = sum(r["family"] in group for r in first)
        if n:
            row(f"**{tag}** /{n}", lambda q: f"{(s := sum(good(r) for r in q if r['family'] in group))} ({s / n:.0%})")
    row("contact", lambda q: sum(r["hit"] and not r.get("kick") for r in q))
    row("fall", lambda q: sum(r["fall"] for r in q))
    row("not arrived", lambda q: sum(not r["arrived"] and not r["fall"] and not good(r) for r in q))
    if "v2" in R:
        for n in R:
            if n in ("v2", "planner"):
                continue
            w = sum(good(a) and not good(b) for a, b in zip(R["v2"], R[n]))
            l = sum(good(b) and not good(a) for a, b in zip(R["v2"], R[n]))
            print(f"v2 vs {n}: only v2 {w}, only {n} {l}, sign p={sign(w, l):.2g}")


main()
