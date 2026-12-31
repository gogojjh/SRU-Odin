"""Export a checkpoint and its depth encoder to ONNX and compare both with PyTorch over a sequence.

usage: export.py CHECKPOINT.pt ENCODER.pth OUT_DIR NAME
"""

import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from rsl_rl.modules import ActorCriticSRU

import encoders
from env import STATE
from train import POLICY


def main(checkpoint: str, encoder: str, out: str, name: str) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = {k: v for k, v in POLICY.items() if k != "class_name"}
    net = ActorCriticSRU(STATE + 2560, STATE + 1 + 3136 + 2560, 3, **cfg).eval()
    net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state_dict"])
    vae = encoders.network(Path(encoder)).eval()
    vae = torch.nn.Sequential(vae.depth_encoder, vae.vae_sampler).eval()  # export restores the mode of the wrapper
    net.export_onnx(str(out), f"nav_policy_{name}.onnx")
    torch.onnx.export(vae, torch.zeros(1, 1, 40, 64), str(out / f"vae_encoder_{name}.onnx"), input_names=["depth"], output_names=["mu"], opset_version=17, dynamic_axes={"depth": {0: "n"}, "mu": {0: "n"}})
    a, b = (ort.InferenceSession(str(out / f), providers=["CPUExecutionProvider"]) for f in (f"vae_encoder_{name}.onnx", f"nav_policy_{name}.onnx"))
    net.memory_a.hidden_states = None
    h = c = np.zeros((1, 1, 512), np.float32)
    rng, worst = torch.Generator().manual_seed(0), [0.0, 0.0]
    with torch.no_grad():
        for _ in range(60):
            image = torch.rand(1, 1, 40, 64, generator=rng) * 8
            state = torch.randn(1, STATE, generator=rng)
            feature = vae(image).flatten(1)
            mu = a.run(None, {"depth": image.numpy()})[0].reshape(1, -1)
            raw, h, c = b.run(None, {"obs": np.concatenate([state.numpy(), mu], 1), "h_in": h, "c_in": c})
            want = net.act_inference(torch.cat([state, feature], 1))
            worst = [max(worst[0], float(np.abs(mu - feature.numpy()).max())), max(worst[1], float(np.abs(raw - want.numpy()).max()))]
    print("largest difference: encoder %.1e, action %.1e" % tuple(worst), [(i.name, i.shape) for i in b.get_inputs()])


if __name__ == "__main__":
    main(*sys.argv[1:])
