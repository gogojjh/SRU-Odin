"""Simulator settings shared by collection and evaluation. Import before hillrig.

1. FixedCuboid sets torsionalPatchRadius=1.0 and minTorsionalPatchRadius=0.8, which
   locks yaw for a robot standing on a stair or landing (slab_check.py). Feet are a
   few centimetres wide, and the ground plane has no such patch.
2. Scenes up to 13 m need wider spacing, and descents start on a platform.
3. The external harness drives at 0.6 m/s; use the calibration of locomotion_teacher.
"""

import importlib.util
import sys
from pathlib import Path

SPACING = 32.0


def _load(name: str, path: Path, *pairs) -> None:
    text = path.read_text()
    for a, b in pairs:
        if a not in text:
            raise ValueError(f"{path} changed: {a}")
        text = text.replace(a, b)
    module = importlib.util.module_from_spec(importlib.util.spec_from_file_location(name, path))
    sys.modules[name] = module
    exec(compile(text, str(path), "exec"), module.__dict__)


def patch() -> None:
    import importlib

    from isaacsim.core.utils.stage import get_current_stage
    from pxr import PhysxSchema

    _load("landscape", Path(__file__).with_name("landscape.py"))
    rig = Path(importlib.util.find_spec("hillrig").origin)
    _load("hillrig", rig, ("*16.", f"*{SPACING}"), ("floor=16.", f"floor={SPACING}"),
          ("self.start[:,2]=.302+rig.STAND_SPAWN_GAP_M", "self.start[:,2]=.302+rig.STAND_SPAWN_GAP_M+T([c['terrain']['height'] if c.get('terrain') and c['terrain'].get('down') else 0. for c in layouts])[self.order]"))
    import odin
    from locomotion_teacher import command

    odin.command = command
    for name in ("meter", "hillrig"):
        module = importlib.import_module(name)
        make = module.FixedCuboid

        def cuboid(prim_path, _make=make, **kw):
            out = _make(prim_path=prim_path, **kw)
            api = PhysxSchema.PhysxCollisionAPI.Apply(get_current_stage().GetPrimAtPath(prim_path))
            api.CreateTorsionalPatchRadiusAttr().Set(0.0)
            api.CreateMinTorsionalPatchRadiusAttr().Set(0.0)
            return out

        module.FixedCuboid = cuboid
