"""PPO with a left-right consistency term: in the mirrored world the policy must give the mirrored command.

Mirrored scenes alone leave the policy free to prefer one side. The camera sits 9 cm left of the centre, so the
environment renders the mirrored view (env.depth(mirrored=True)); flipping the image would be wrong.

A second memory follows the mirrored view through the whole episode. Comparing both from an empty memory
instead let the network satisfy the term by standing still whenever its memory is empty, which is how every
real run starts.
"""

import torch
from rsl_rl.algorithms import ppo
from rsl_rl.modules import ActorCriticSRU

FEATURES = 2560
STATE_SIGN = [1, -1, 1, -1, 1, -1, 1, -1, 1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]
ACTION_SIGN = [1, -1, -1]


def fresh_starts(share: float = 0.5) -> None:
    """Start a share of the episodes with an empty memory, as on the robot; the rest take another robot's."""

    def reset(self, dones=None):
        states = [m for m in (self.memory_a.hidden_states, getattr(self, "mirrored", None)) if m is not None]
        ids = (dones == 1).nonzero(as_tuple=True)[0] if dones is not None else []
        if not len(ids) or not states:
            return
        source = torch.randint(0, dones.shape[0], (len(ids),), device=ids.device)
        keep = (torch.rand(len(ids), 1, device=ids.device) >= share).float()
        for state in states:  # the same source for both memories, so they stay mirror images
            for h in state:
                h[..., ids, :] = h[..., source, :].clone() * keep

    ActorCriticSRU.reset = reset


def install(weight: float) -> None:
    """Teach the network class about the extra image and replace the runner's PPO."""
    import rsl_rl.runners.on_policy_runner as runner

    build, look = ActorCriticSRU.__init__, ActorCriticSRU.process_actor_input
    ActorCriticSRU.__init__ = lambda self, n, *a, **k: build(self, n - FEATURES, *a, **k)
    ActorCriticSRU.process_actor_input = lambda self, x, *a, **k: look(self, x[..., : x.shape[-1] - FEATURES], *a, **k)

    class MirrorPPO(ppo.PPO):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.sign = torch.tensor(STATE_SIGN, dtype=torch.float32, device=self.device)
            self.flip = torch.tensor(ACTION_SIGN, dtype=torch.float32, device=self.device)
            self.asymmetry, self.track = 0.0, []
            self.actor_critic.mirrored = None

        def other(self, obs: torch.Tensor) -> torch.Tensor:
            s = obs.shape[-1] - 2 * FEATURES
            return torch.cat([obs[..., :s] * self.sign, obs[..., s + FEATURES :], obs[..., s : s + FEATURES]], -1)

        def act(self, obs, critic_obs):
            actions = super().act(obs, critic_obs)
            net, own = self.actor_critic, self.actor_critic.memory_a.hidden_states
            if net.mirrored is None:
                net.mirrored = tuple(torch.zeros_like(h) for h in own)
            self.track.append([h.clone() for h in net.mirrored])
            net.memory_a.hidden_states = net.mirrored
            net.process_actor_input(self.other(obs), None, None)
            net.mirrored, net.memory_a.hidden_states = net.memory_a.hidden_states, own
            return actions

        def update(self, it: int, last: int):
            net, act, total = self.actor_critic, self.actor_critic.act, []
            begins = torch.ones_like(self.storage.dones.squeeze(-1), dtype=torch.bool)
            begins[1:] = self.storage.dones.squeeze(-1)[:-1] > 0
            # (layers, all trajectories, size), in the order of the recurrent mini-batches
            starts = [torch.stack([t[k] for t in self.track]).permute(2, 0, 1, 3)[begins.T].transpose(0, 1).contiguous() for k in range(2)]
            self.track, at = [], 0

            def with_mirror(obs, masks=None, hidden_states=None, dropout_masks=None):
                nonlocal at
                out = act(obs, masks=masks, hidden_states=hidden_states, dropout_masks=dropout_masks)
                n = obs.shape[1]
                memory = [h[:, at : at + n] for h in starts]
                at = (at + n) % starts[0].shape[1]
                seen = net.process_actor_input(self.other(obs), masks, memory)
                gap = (net.actor(net.linear_dropout_actor(seen, dropout_masks)) - net.action_mean.detach() * self.flip).square().mean()
                self.pending = weight * gap
                total.append(gap.detach())
                return out

            net.act = with_mirror
            clear = self.optimizer.zero_grad
            try:
                self.optimizer.zero_grad = lambda *a, **k: (clear(*a, **k), self.pending.backward())
                result = super().update(it, last)
            finally:
                net.act, self.optimizer.zero_grad = act, clear
            self.asymmetry = float(torch.stack(total).mean().sqrt())
            return result

    runner.PPO = MirrorPPO
