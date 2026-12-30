"""Frozen depth and height encoders of sru-navigation-sim, loaded without Isaac Lab."""

import importlib.util
import os
from pathlib import Path

import torch

NAV = Path(os.environ.get("SRU_NAV_SIM", Path(__file__).resolve().parents[1] / "mount/sru-navigation-sim")) / "isaaclab_nav_task/navigation"
WEIGHTS = NAV / "assets/data/Policies"
DEPTH_WEIGHTS = WEIGHTS / "depth_encoder/vae_pretrain_new.pth"
HEIGHT_WEIGHTS = WEIGHTS / "heightscan_encoder/vae_heightscan3.pth"


def network(weights: Path = None) -> torch.nn.Module:
    """The VAE shared by depth images and height scans: 64 channels at one eighth of the resolution."""
    spec = importlib.util.spec_from_file_location("sru_vae", NAV / "mdp/heightscan_utils/heightscan_encoder.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    net = module.VAENet(64)
    if weights is not None:
        net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    return net


def frozen(weights: Path, device: str, shape: tuple, half: bool = True):
    """Return a function (n, h, w) -> (n, features) in evaluation mode."""
    net = network(weights).to(device).eval().requires_grad_(False)
    net = torch.nn.Sequential(net.depth_encoder, net.vae_sampler).to(memory_format=torch.channels_last)

    def encode(x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad(), torch.autocast("cuda", torch.float16, enabled=half):
            y = net(x.view(-1, 1, *shape).contiguous(memory_format=torch.channels_last))
        return y.float().flatten(1)

    return encode
