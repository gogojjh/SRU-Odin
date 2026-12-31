"""Average checkpoints that share an ancestor: blend.py OUT.pt A.pt B.pt ..."""

import sys

import torch

out, *paths = sys.argv[1:]
rows = [torch.load(p, map_location="cpu", weights_only=True) for p in paths]
mean = {k: sum(r["model_state_dict"][k].double() for r in rows).div(len(rows)).to(v.dtype) if v.is_floating_point() else v for k, v in rows[0]["model_state_dict"].items()}
torch.save({"model_state_dict": mean, "optimizer_state_dict": rows[0]["optimizer_state_dict"], "iter": 0, "infos": None}, out)
print(out, "from", len(rows))
