"""Remove Isaac's 1 m default torsional friction patch from evaluation solids.

FixedCuboid sets torsionalPatchRadius=1.0 and minTorsionalPatchRadius=0.8, which
locks yaw for a robot standing on a stair or landing (slab_check.py). Feet are a
few centimetres wide, and the ground plane has no such patch.
"""


def patch() -> None:
    import importlib

    from isaacsim.core.utils.stage import get_current_stage
    from pxr import PhysxSchema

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
