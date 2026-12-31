"""Sit the Isaac Sim exams of go2_actor with a policy trained from scratch.

usage: exam.py OUT CASES.json DEPTH_ENCODER.pth NAME=checkpoint.pt [...]
The legs, contacts, scenes and scoring are those of ood_eval.py. Only the camera shrinking, the depth encoder,
the command scale and the heading input differ, because they belong to the policy.
"""

import os
import sys
import traceback

import numpy as np


def policy(path: str, _session):
    import torch
    from rsl_rl.modules import ActorCriticSRU

    from env import STATE
    from train import POLICY

    cfg = {k: v for k, v in POLICY.items() if k != "class_name"}
    net = ActorCriticSRU(STATE + 2560, STATE + 1 + 3136 + 2560, 3, **cfg).to("cuda").eval()
    net.load_state_dict(torch.load(path, map_location="cuda", weights_only=True)["model_state_dict"])

    def act(obs, h, c, *_):
        if not h.any():
            net.memory_a.hidden_states = None
        full = obs if obs.shape[1] == STATE + 2560 else torch.cat([obs[:, :16], torch.zeros_like(obs[:, :3]), obs[:, 16:]], 1)
        return net.act_inference(full), torch.ones_like(h), c

    return act


def main(out: str, cases: str, encoder: str, *jobs: str) -> None:
    from physics_fix import patch

    patch()  # must run before the rig is imported
    slow, cap = (float(os.environ.get(k, d)) for k, d in (("SRU_SCALE_VX", 1.5), ("SRU_CAP_VX", 9.0)))  # other speed limits
    import torch
    import disturb
    import encoders
    import frozen
    import hill_scene
    import locomotion_teacher
    import ood_eval
    import sensor
    from env import LIMIT

    class OdinPooled(hill_scene.HillScene):
        """Exam scene seen through the new image pipeline."""

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.rays = sensor.rays("cuda")
            if os.environ.get("SRU_SIM_CAMERA"):  # the Go2 simulation crops 48 rows at the top and the bottom
                whole, sensor.HEIGHT, sensor.CY = (sensor.HEIGHT, sensor.CY), 1200, sensor.CY - 48
                self.rays = sensor.rays("cuda")
                sensor.HEIGHT, sensor.CY = whole

        def depth(self, xyz, R, i):
            origin = (xyz + (R * self.offset).sum(-1))[:, None, :]
            return sensor.pool(self.raycast(origin, self.rays @ R.transpose(1, 2)))[:, None]

        def control(self, raw):
            cmd = raw.tanh() * torch.tensor([slow, *LIMIT[1:]], device=raw.device)
            return torch.cat([cmd[:, :1].clamp(max=cap), cmd[:, 1:]], 1)

    class PlainDrift(disturb.Drift):
        """Scripted opening in m/s and rad/s, for a policy without the 1.10 and 0.85 command gains."""

        def apply(self, raw, t):
            if t >= len(self.on):
                return raw, torch.zeros(len(raw), dtype=torch.bool, device=raw.device)
            led = (self.cmd[t] / torch.tensor([slow, *LIMIT[1:]], device=raw.device)).clamp(-0.95, 0.95).atanh()
            return torch.where(self.on[t][:, None], led, raw), self.on[t]

    disturb.Drift = PlainDrift
    locomotion_teacher.VX = slow / 1.1  # the imposed first contact divides by this gain
    encode = encoders.frozen(encoder if os.path.isfile(encoder) else encoders.DEPTH_WEIGHTS, "cuda", (40, 64))
    hill_scene.HillScene, frozen.Encoder, ood_eval.policy = OdinPooled, lambda: encode, policy
    ood_eval.main([out, cases, *jobs])


if __name__ == "__main__":
    argv, sys.argv = sys.argv[1:], sys.argv[:1]
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "width": 320, "height": 240}, experience=os.environ.get("SRU_EXPERIENCE", ""))
    try:
        main(*argv)
        print("BATCH_DONE", flush=True)
    except BaseException:
        traceback.print_exc()
    finally:
        app.close()
