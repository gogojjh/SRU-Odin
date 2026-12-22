"""Frozen, differentiable reconstruction of the deployed Go2 actor for offline tuning."""

import hashlib
from pathlib import Path

import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F

models = Path(__file__).resolve().parents[2] / "Deployment/models"
nav, vae = models / "nav_policy.onnx", models / "vae_encoder.onnx"


def verify():
    for p, h in [
        (nav, "f1410cb77ee7897874d69ee7ba4c4814c2388810367b1ae4627bb3c12b523f1b"),
        (vae, "de70c217c91ef916b877d81c7a134e00d861d6b282f7de2489984b1818596cd0"),
    ]:
        assert hashlib.sha256(p.read_bytes()).hexdigest() == h, p


verify()


def session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def weights(graph, device):
    return {
        w.name: torch.tensor(onnx.numpy_helper.to_array(w), device=device)
        for w in graph.initializer
    }


class Actor:
    def __init__(self, device="cuda"):
        p = weights(onnx.load(nav).graph, device)
        self.p = p
        self.device = device
        self.w = torch.cat([p["actor.4.weight"], p["actor.4.bias"][:, None]], 1)
        self.pos = p["onnx::Add_557"].view(1, 64, 40)
        self.att = {k.replace("attn_image_net.", ""): v for k, v in p.items()}
        self.att.update(
            {
                "ffn.0.weight": p["onnx::MatMul_566"].T.contiguous(),
                "ffn.2.weight": p["onnx::MatMul_567"].T.contiguous(),
            }
        )
        self.qw, self.kvw = p["attn_image_net.cross_attn.in_proj_weight"].split(
            [64, 128], 0
        )
        self.qb, self.kvb = p["attn_image_net.cross_attn.in_proj_bias"].split(
            [64, 128], 0
        )
        self.sw = p["onnx::MatMul_558"].T.contiguous()

    def visual(self, img):
        a = self.att
        t = (img.reshape(-1, 64, 40) + self.pos).transpose(1, 2).contiguous()

        def norm(x, k):
            return F.layer_norm(x, (64,), a[k + ".weight"], a[k + ".bias"])

        qkv = (
            F.linear(norm(t, "norm1"), self.sw, a["self_attn.in_proj_bias"])
            .view(-1, 40, 3, 4, 16)
            .permute(2, 0, 3, 1, 4)
        )
        h = (
            F.scaled_dot_product_attention(*qkv.unbind(0))
            .transpose(1, 2)
            .reshape(-1, 40, 64)
        )
        t = t + F.linear(
            h, a["self_attn.out_proj.weight"], a["self_attn.out_proj.bias"]
        )
        y = F.elu(F.linear(norm(t, "norm2"), a["ffn.0.weight"], a["ffn.0.bias"]))
        t = t + F.elu(F.linear(y, a["ffn.2.weight"], a["ffn.2.bias"]))
        return (
            F.linear(t, self.kvw, self.kvb)
            .reshape(-1, 40, 2, 4, 16)
            .permute(0, 2, 3, 1, 4)
            .contiguous()
        )

    def __call__(self, state, kv, h, c):
        a = self.att
        t = F.elu(F.linear(state, a["info_proj.0.weight"], a["info_proj.0.bias"]))
        t = F.elu(F.linear(t, a["info_proj.2.weight"], a["info_proj.2.bias"]))
        q = F.linear(t, self.qw, self.qb).reshape(-1, 4, 1, 16)
        # Explicit cross-attention for stable gradient through query and recurrent state.
        key, val = kv.unbind(1)
        v = ((q * key).sum(-1, keepdim=True) * 0.25).softmax(2)
        y = F.linear(
            (v * val).sum(2).view(-1, 64),
            a["cross_attn.out_proj.weight"],
            a["cross_attn.out_proj.bias"],
        )
        mem = torch.cat([y, state], 1)
        p = self.p

        def linear(x, k):
            return F.linear(x, p[k + ".weight"], p[k + ".bias"])

        i, f, o, g = linear(torch.cat([mem, h], 1), "rnn.cells.0.linear_all").chunk(
            4, 1
        )
        i, f, o = i.sigmoid(), f.sigmoid(), o.sigmoid()
        tx = linear(mem, "rnn.cells.0.transform_gate")
        f = i * (1 - (1 - f).square()) + (1 - i) * f.square()
        c = f * c + (1 - f) * (tx * g).tanh()
        h = o * c.tanh()
        y = F.elu(linear(h, "linear"))
        y = F.elu(linear(y, "actor.0"))
        z = F.elu(linear(y, "actor.2"))
        raw = linear(z, "actor.4")

        return raw, h, c, z


class Encoder:
    """Apply the frozen conv graph to (B,1,40,64). FPN shapes are fixed."""

    def __init__(self, device="cuda"):
        g = onnx.load(vae).graph
        p = weights(g, device)
        self.ops = []
        for n in g.node:
            kind = n.op_type
            if kind == "Conv":
                att = {v.name: onnx.helper.get_attribute_value(v) for v in n.attribute}
                attr = (
                    p[n.input[1]].contiguous(memory_format=torch.channels_last),
                    p[n.input[2]],
                    tuple(att["strides"]),
                    tuple(att["pads"][:2]),
                    tuple(att["dilations"]),
                    att["group"],
                )
            elif kind == "Add":
                attr = n.input[1]
            elif kind == "Relu":
                attr = None
            elif kind == "Resize":
                # Resize to the spatial size of the other input of the next Add.
                attr = next(
                    j.input[0]
                    for j in g.node
                    if j.op_type == "Add" and j.input[1] == n.output[0]
                )
            else:
                assert kind in {
                    "Constant",
                    "Shape",
                    "Gather",
                    "Unsqueeze",
                    "Slice",
                    "Cast",
                    "Concat",
                }
                continue
            self.ops.append((kind, n.input[0], n.output[0], attr))
        self.last = {
            key: i
            for i, (k, inp, out, attr) in enumerate(self.ops)
            for key in ([inp, attr] if k in ["Add", "Resize"] else [inp])
        }

    def __call__(self, x):
        vals = {
            "input": x.reshape(-1, 1, 40, 64).contiguous(
                memory_format=torch.channels_last
            )
        }
        for i, (k, inp, out, attr) in enumerate(self.ops):
            cur = vals[inp]
            if k == "Conv":
                v = F.conv2d(cur, *attr)
            if k == "Relu":
                v = F.relu(cur)
            if k == "Add":
                v = cur + vals[attr]
            if k == "Resize":
                v = F.interpolate(cur, size=vals[attr].shape[-2:], mode="nearest")
            vals[out] = v
            if self.last[inp] == i:
                del vals[inp]
            if k in ["Add", "Resize"] and self.last[attr] == i:
                del vals[attr]
        return vals["mu"].contiguous()
