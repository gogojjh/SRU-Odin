"""Average fitted policies of the same training line. usage: average.py TAG SOURCE SOURCE ..."""
import sys

import torch

from frozen import Actor
from sequence_fit import load_memory, save
from student import Student, root

tag, sources = sys.argv[1], sys.argv[2:]
net, mem = Student().cuda(), load_memory(None, Actor())
for model, end in ((net, ".pt"), (mem, ".mem")):
    parts = [torch.load(root / (s + end), weights_only=True) for s in sources]
    model.load_state_dict({k: sum(p[k] for p in parts) / len(parts) for k in parts[0]})
save(net, mem, tag)
