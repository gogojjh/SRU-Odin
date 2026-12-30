"""PPO with a left-right consistency term: in the mirrored world the policy must give the mirrored command.

Mirrored scenes alone leave the policy free to prefer one side. The camera sits 9 cm left of the centre, so the
environment renders the mirrored view (env.depth(mirrored=True)); flipping the image would be wrong.
"""

import torch
from rsl_rl.algorithms import ppo
from rsl_rl.modules import ActorCriticSRU

FEATURES = 2560
STATE_SIGN = [1, -1, 1, -1, 1, -1, 1, -1, 1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]
ACTION_SIGN = [1, -1, -1]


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
            self.asymmetry = 0.0

        def update(self, it: int, last: int):
            net, act, total = self.actor_critic, self.actor_critic.act, []

            def with_mirror(obs, masks=None, hidden_states=None, dropout_masks=None):
                """The first network call of each mini-batch also computes the consistency loss."""
                s = obs.shape[-1] - 2 * FEATURES
                other = torch.cat([obs[..., :s] * self.sign, obs[..., s + FEATURES :], obs[..., s : s + FEATURES]], -1)
                zero = [torch.zeros_like(h) for h in hidden_states]
                mean = lambda x: net.actor(net.linear_dropout_actor(net.process_actor_input(x, masks, zero), dropout_masks))
                gap = (mean(other) - mean(obs) * self.flip).square().mean()
                self.pending = weight * gap
                total.append(gap.detach())
                return act(obs, masks=masks, hidden_states=hidden_states, dropout_masks=dropout_masks)

            net.act = with_mirror
            step, clip = self.optimizer.zero_grad, self.pending_backward
            try:
                self.optimizer.zero_grad = lambda *a, **k: (step(*a, **k), clip())
                out = super().update(it, last)
            finally:
                net.act, self.optimizer.zero_grad = act, step
            self.asymmetry = float(torch.stack(total).mean().sqrt())
            return out

        def pending_backward(self) -> None:
            """Accumulate the gradient of the consistency loss right after the gradients were cleared."""
            self.pending.backward()

    runner.PPO = MirrorPPO
