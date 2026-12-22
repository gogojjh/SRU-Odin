import hashlib
import sys

import numpy as np
import torch

from frozen import Actor, Encoder, nav, onnx, session, verify
from sim import D
from student import Student, configure, features, root


def audit(tag):
    a = Actor()
    verify()
    model = onnx.load(root / (tag + ".onnx"))
    ref = onnx.load(nav)
    prior = onnx.load(root / "mixrev24.onnx")

    def data(m):
        return {w.name: onnx.numpy_helper.to_array(w) for w in m.graph.initializer}

    flat = data(prior)
    new = data(model)
    orig = data(ref)
    onnx.checker.check_model(model)
    weights = [k for k in orig if k.startswith("actor.")]
    assert len(weights) == 6
    base = torch.load(root / "rev24.pt", map_location="cpu", weights_only=True)
    sd = torch.load(root / (tag + ".pt"), map_location="cpu", weights_only=True)
    for k in weights:
        old = flat["flat/" + k]
        assert np.array_equal(old, base[k[6:]].numpy())
        assert not np.array_equal(old, new[k])
        assert np.array_equal(sd[k].numpy(), new[k])
        print(
            k,
            "relative_delta",
            float(np.linalg.norm(new[k] - old) / np.linalg.norm(old)),
        )
    for k in orig:
        if k not in weights:
            assert np.array_equal(orig[k], new[k]), k
    prefix = len(ref.graph.node) - 5
    assert list(model.graph.node[:prefix]) == list(ref.graph.node[:prefix])
    ops = sorted({n.op_type for n in model.graph.node[prefix:]})
    print("new actor ops", ops, "weights", sum(new[k].size for k in weights))
    assert not {"Where", "If", "Greater", "Less", "ArgMax", "Loop"}.intersection(ops)
    s = session(root / (tag + ".onnx"))
    net = Student().cuda()
    net.load_state_dict(sd)
    net.eval()
    with torch.no_grad():
        for n in (1, 7, 23):
            state = torch.randn(n, 16, device=D) * 0.13
            img = Encoder()(torch.rand(n, 1, 40, 64, device=D) * 3)
            h = torch.randn(n, 512, device=D) * 0.1
            c = torch.randn_like(h) * 0.1
            inp = torch.cat([state, img.flatten(1)], 1)
            _, hh, cc, _ = a(state, a.visual(img), h, c)
            y = net(features(a, hh), inp)
            pred, H, C = s.run(
                None,
                {
                    "obs": inp.cpu().numpy(),
                    "h_in": h.cpu().numpy()[None],
                    "c_in": c.cpu().numpy()[None],
                },
            )
            err = max(
                np.abs(q.cpu().numpy() - w).max()
                for q, w in [(y, pred), (hh, H[0]), (cc, C[0])]
            )
            print("batch", n, "max_abs", err)
            assert err < 0.00025 and np.isfinite(pred).all()
    print("OK", tag, hashlib.sha256((root / (tag + ".onnx")).read_bytes()).hexdigest())


if __name__ == "__main__":
    configure()
    audit(sys.argv[1])
