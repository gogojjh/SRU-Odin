"""Run the original matched evaluation with corrected contact friction.

usage: legacy_eval.py {extended|hill_runner} OUT N SEED CASES.json movie POLICY_WITHOUT_SUFFIX
The original modules are imported unchanged from PYTHONPATH.
"""

import importlib
import sys
import traceback

if __name__ == "__main__":
    stage, *args = sys.argv[1:]
    sys.argv = sys.argv[:1]
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "width": 320, "height": 240})
    try:
        import torch

        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.manual_seed(371)
        from physics_fix import patch

        patch()
        importlib.import_module(stage).run(args)
        print("BATCH_DONE", flush=True)
    except BaseException:
        traceback.print_exc()
    finally:
        app.close()
