"""Train SRU from scratch in the fast Go2 world with PPO (default) or the paper's MDPO.

usage: train.py NAME [key=value ...]   keys and defaults are in CONFIG
"""

import json
import math
import os
import sys
import threading
import time
from pathlib import Path

import torch

CONFIG = dict(algorithm="PPO", envs=2048, iterations=15000, seed=1, pool=8192, refresh=250, depth_weights="", start="", gamma=0.995, entropy=0.001, lr=1e-3, kl=0.01, save=250, forget=1, vclip=0.0, steps=16, batches=4, floor=0.3, mirror=0.5, stray=0.5)
POLICY = dict(class_name="ActorCriticSRU", init_noise_std=1.0, actor_hidden_dims=[512, 256, 128], critic_hidden_dims=[512, 256, 128], activation="elu", rnn_hidden_size=512, rnn_type="lstm_sru", rnn_num_layers=1, dropout=0.2, num_cameras=1, image_input_dims=(64, 5, 8), height_input_dims=(64, 7, 7))


def runner_config(c: dict) -> dict:
    """Values of B2WNavMDPORunnerCfg and B2WNavPPORunnerCfg."""
    algorithm = dict(class_name=c["algorithm"], value_loss_coef=1.0, use_clipped_value_loss=c["vclip"] > 0, clip_param=0.2, value_clip_param=c["vclip"], entropy_coef=c["entropy"], num_learning_epochs=5, num_mini_batches=c["batches"], learning_rate=c["lr"], schedule="exponential" if c["algorithm"] == "MDPO" else "adaptive", gamma=c["gamma"], lam=0.95, desired_kl=c["kl"], max_grad_norm=1.0)
    return dict(num_steps_per_env=c["steps"], save_interval=c["save"], empirical_normalization=False, reward_shifting_value=0.0, logger="tensorboard", policy=dict(POLICY), algorithm=algorithm)


def bound_values(limit: float = 25.0) -> None:
    """Keep the critic inside the range of possible returns (at most about 19). Without it, it diverged in some runs."""
    from rsl_rl.modules import ActorCriticSRU

    free = ActorCriticSRU.evaluate
    ActorCriticSRU.evaluate = lambda self, *a, **k: limit * torch.tanh(free(self, *a, **k) / limit)


def forgetful_critic() -> None:
    """Give the critic no memory across steps. It sees the full state; carried-over memory made it diverge.

    Its hidden state lives through hundreds of weight updates in one episode. The actor keeps its memory.
    """
    from rsl_rl.modules import ActorCriticSRU
    from rsl_rl.modules.actor_critic_sru import MemorySRU, unpad_trajectories

    build, forward = ActorCriticSRU.__init__, MemorySRU.forward

    def init(self, *a, **k):
        build(self, *a, **k)
        self.memory_c.single_step = True

    def step(self, x, masks=None, hidden_states=None):
        if not getattr(self, "single_step", False):
            return forward(self, x, masks, hidden_states)
        n = self.rnn.num_layers, x.shape[:-1].numel(), self.rnn.hidden_size
        zero = x.new_zeros(n)
        out = self.rnn(x.reshape(1, -1, x.shape[-1]), (zero, zero))[0].view(*x.shape[:-1], -1)
        if masks is not None:
            return unpad_trajectories(out, masks)
        self.hidden_states = (zero, zero)  # stored by rsl_rl, not used
        return out.unsqueeze(0)

    ActorCriticSRU.__init__, MemorySRU.forward = init, step


class Feeder(threading.Thread):
    """Keep a fresh pool of scenes ready so layouts are not memorised."""

    def __init__(self, seed: int, count: int):
        super().__init__(daemon=True)
        self.seed, self.count, self.rows, self.wanted = seed, count, None, threading.Event()
        self.wanted.set()
        self.start()

    def run(self) -> None:
        from world import make_scenes

        while True:
            self.wanted.wait()
            self.wanted.clear()
            self.seed += 1
            self.rows = make_scenes(self.seed, self.count)

    def take(self):
        rows, self.rows = self.rows, None
        if rows is not None:
            self.wanted.set()
        return rows


def main(name: str, c: dict) -> None:
    import encoders
    import env as env_module
    from env import Go2World
    from rsl_rl.runners import OnPolicyRunner
    from world import World, make_scenes

    bound_values()
    import mirror

    mirror.fresh_starts()
    if c["mirror"]:
        mirror.install(c["mirror"])
        Go2World.both_sides = True
    if c["forget"]:
        forgetful_critic()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    out = Path(os.environ["SRU_RUNS"]) / name
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(c, indent=1))
    device, t = "cuda:0", time.time()
    world = World(make_scenes(c["seed"] * 1000, c["pool"]), device)
    print("scenes", world.n, "in", round(time.time() - t), "s", flush=True)
    depth = encoders.frozen(Path(c["depth_weights"] or encoders.DEPTH_WEIGHTS), device, (40, 64))
    env_module.STRAY = c["stray"]
    env = Go2World(world, c["envs"], depth, encoders.frozen(encoders.HEIGHT_WEIGHTS, device, (51, 51)), c["seed"])
    torch.manual_seed(c["seed"])
    runner = OnPolicyRunner(env, runner_config(c), log_dir=str(out), device=device)
    if c["start"]:
        runner.load(c["start"], load_optimizer=False)
        runner.current_learning_iteration = 0
    feeder = Feeder(c["seed"] * 1000 + 1, c["pool"])
    log, best = runner.log, {"rate": 0.0}
    nets = [runner.alg.actor_critic_1, runner.alg.actor_critic_2] if runner.is_mdpo else [runner.alg.actor_critic]

    def logged(loc: dict) -> None:
        with torch.no_grad():  # exploration must not die out, the adaptive learning rate would follow it down
            for net in nets:
                net.log_std.clamp_(min=math.log(c["floor"]))
        it, stats = loc["it"], {k: float(v) for k, v in env.log.items()}
        std = float((runner.alg.actor_critic_1 if runner.is_mdpo else runner.alg.actor_critic).action_std.mean())
        row = dict(it=it, t=round(time.time() - t), std=round(std, 4), lr=runner.alg.learning_rate, value=loc["mean_value_loss"], asym=round(getattr(runner.alg, "asymmetry", 0.0), 3), collect=round(loc["collection_time"], 2), learn=round(loc["learn_time"], 2), **{k: round(v, 4) for k, v in stats.items()})
        with open(out / "log.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        if it % 50 == 0:
            print(json.dumps(row), flush=True)
            log(loc)
        rate = stats.get("Success/all", 0.0)
        if it % c["save"] == 0 and rate > best["rate"]:
            best["rate"] = rate
        if it > 1000 and rate < best["rate"] - 0.15:
            print("STOP: success fell from", best["rate"], "to", rate, flush=True)
            runner.save(str(out / f"stopped_{it}.pt"))
            os._exit(3)
        if it and it % c["refresh"] == 0:
            rows = feeder.take()
            if rows is not None:
                env.world = World(rows, device)
                env.reset()

    runner.log = logged
    runner.learn(c["iterations"], init_at_random_ep_len=True)
    print("DONE", flush=True)
    os._exit(0)


if __name__ == "__main__":
    c = dict(CONFIG)
    for a in sys.argv[2:]:
        k, v = a.split("=", 1)
        c[k] = type(CONFIG[k])(float(v)) if isinstance(CONFIG[k], int) else type(CONFIG[k])(v)
    main(sys.argv[1], c)
