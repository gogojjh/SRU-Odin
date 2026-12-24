"""Measure warm single-frame latency with the deployed encoder and actor, without ROS."""

import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from sru_nav_go2.model import LearningModel

MODELS = Path(__file__).resolve().parents[1] / "models"
POLICIES = (
    "nav_policy.onnx",
    "nav_policy_r65.onnx",
    "nav_policy_recovery.onnx",
    "nav_policy_landing.onnx",
    "nav_policy_landing_v2.onnx",
    "nav_policy_landing_v3.onnx",
    "nav_policy_landing_v4.onnx",
)


def benchmark(name, frames):
    model = LearningModel(
        str(MODELS / "vae_encoder.onnx"),
        str(MODELS / name),
        original_policy=name == "nav_policy.onnx",
        intra_op_num_threads=4,
    )
    last = [0.0, 0.0, 0.0]
    times = []
    for i in range(340):
        image = frames[i % len(frames)]
        start = time.perf_counter_ns()
        command, last, _ = model.predict(
            [0.2, 0.0, 0.0],
            [0.0] * 3,
            [0.0, 0.0, -1.0],
            last,
            [2.0, 0.1, 0.0],
            [0.0] * 3,
            [1.0, 0.0, 0.0, 0.0],
            image,
        )
        elapsed_ms = (time.perf_counter_ns() - start) / 1e6
        if not np.isfinite(command).all():
            raise ValueError(f"Non-finite command from {name}")
        if i >= 40:
            times.append(elapsed_ms)
    return times


def main():
    frames = (
        np.random.default_rng(123).uniform(0.3, 5.0, (12, 480, 640)).astype(np.float32)
    )
    print("ONNX Runtime", ort.__version__, ort.get_available_providers())
    samples = {name: [] for name in POLICIES}
    for offset in range(len(POLICIES)):
        for name in POLICIES[offset:] + POLICIES[:offset]:
            samples[name].extend(benchmark(name, frames))
    for name, values in samples.items():
        median, p95 = np.percentile(values, [50, 95])
        print(f"{name}  n={len(values)}  median={median:.2f} ms  p95={p95:.2f} ms")


if __name__ == "__main__":
    main()
