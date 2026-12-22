import io
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from frozen import nav, onnx, verify
from sim import D, T

root = Path(os.environ.get("GO2_RUN_DIR", ".")).resolve()


def locate(folder):
    files = list((root / folder).glob("*-0/*.npz"))
    if len(files) != 1:
        raise ValueError(f"Expected one rollout in {root / folder}, found {len(files)}")
    return str(files[0].with_suffix(""))


def configure(seed=375):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    print("using", torch.cuda.get_device_name(), flush=True)


def features(a, h):
    return F.elu(F.linear(h, a.p["linear.weight"], a.p["linear.bias"]))


def sample(x, n):
    return x[torch.randint(len(x), (n,), device=D)]


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 3),
        )
        self.register_buffer("mean", torch.zeros(1, 64, 1))
        self.register_buffer("scale", torch.ones(1, 64, 1))
        self.patch = nn.Sequential(
            nn.Linear(64, 32), nn.ELU(), nn.Linear(32, 16), nn.ELU()
        )
        self.context = nn.Sequential(nn.Linear(656, 160), nn.ELU(), nn.Linear(160, 256))
        nn.init.zeros_(self.context[-1].weight)
        nn.init.zeros_(self.context[-1].bias)

    def forward(self, x, obs):
        visual = (obs[:, 16:].reshape(-1, 64, 40) - self.mean) / self.scale
        key = self.patch(visual.transpose(1, 2)).flatten(1)
        extra = self.context(torch.cat([key, obs[:, :16]], 1))
        # Single neural actor. No velocity post-processing or policy selection.
        y = self.actor[0](x) + extra
        for l in list(self.actor.children())[1:]:
            y = l(y)
        return y


def dump(net, label):
    verify()
    base = onnx.load(nav)
    g = base.graph
    if [n.op_type for n in g.node[-5:]] != ["Gemm", "Elu", "Gemm", "Elu", "Gemm"]:
        raise ValueError("Unexpected frozen actor layout")
    del g.node[-5:]
    for v in list(g.initializer):
        if v.name.startswith("actor."):
            g.initializer.remove(v)
    b = io.BytesIO()
    net.eval()
    torch.onnx.export(
        net,
        (torch.zeros(2, 512, device=D), torch.zeros(2, 2576, device=D)),
        b,
        input_names=["hidden", "obs"],
        output_names=["actions"],
        dynamic_axes={k: {0: "batch"} for k in ["hidden", "obs", "actions"]},
        opset_version=17,
        dynamo=False,
    )
    trained = onnx.load_from_string(b.getvalue()).graph
    for t in trained.initializer:
        g.initializer.append(t)
    for n in trained.node:
        n.name = "student/" + n.name
        for k, v in enumerate(n.input):
            if v == "hidden":
                n.input[k] = "/activation/Elu_output_0"
            elif v.startswith("/"):
                n.input[k] = "student/" + v
        for k, v in enumerate(n.output):
            if v.startswith("/"):
                n.output[k] = "student/" + v
        g.node.append(n)
    onnx.checker.check_model(base)
    with (root / (label + ".pt")).open("xb") as f:
        torch.save(net.state_dict(), f)
    with (root / (label + ".onnx")).open("xb") as f:
        f.write(base.SerializeToString())
    verify()


def loss(net, z):
    x = z[:, :512]
    obs = z[:, 512:-4]
    pred = net(x, obs)
    u = z[:, -4:-1]
    return (
        (pred.tanh() - u.tanh()).square() * T([1.5, 1.0, 1.2])
    ).mean() + 0.028 * F.smooth_l1_loss(pred, u)


def batches(data):
    return [data[data[:, -1] == i] for i in range(6)]


def draw(groups, sizes=(192, 256, 224, 100, 24, 100)):
    return torch.cat([sample(z, n) for z, n in zip(groups, sizes) if len(z)]).float()


def train():
    configure(93155)
    net = Student().cuda()
    net.actor.load_state_dict(
        torch.load(root / "rev24.pt", map_location="cpu", weights_only=True)
    )
    data = torch.load(root / "dset.pt", map_location=D, weights_only=True)
    groups = batches(data)
    with torch.no_grad():
        pics = sample(data, 9000)[:, 528:-4].float().reshape(-1, 64, 40)
        net.mean.copy_(pics.mean((0, 2), keepdim=True))
        net.scale.copy_(pics.std((0, 2), keepdim=True).clamp_min(0.07))
    opt = torch.optim.AdamW(
        [
            {"params": net.actor.parameters(), "lr": 0.00016},
            {
                "params": list(net.context.parameters()) + list(net.patch.parameters()),
                "lr": 0.00086,
            },
        ],
        eps=1e-6,
        weight_decay=0.0005,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=2600, eta_min=0.000035
    )
    for i in range(2600):
        z = draw(groups)
        z[:, :512] += torch.randn_like(z[:, :512]) * 0.003
        l = loss(net, z)
        opt.zero_grad()
        l.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 0.65)
        opt.step()
        sched.step()
        if i % 250 == 0:
            print(i, l.item(), flush=True)
        if i in [799, 1599, 2599]:
            dump(net, "student" + str(i + 1))


if __name__ == "__main__":
    train()
