"""Go2 + Odin1 navigation environment without a physics engine, for training SRU from scratch.

The body follows a velocity response fitted to recordings of the real robot (response.json), so one
navigation step costs milliseconds. Rewards follow sru-navigation-sim; changes are marked "Go2".
"""

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Tuple

import torch

import sensor
from world import World, cast_boxes

DT, SUBSTEPS = 0.05, 4  # 20 Hz motion, 5 Hz policy
EPISODE_S = 60.0
LIMIT = (1.5, 0.27, 0.9)  # m/s, m/s, rad/s; the bridge clips at the same values
FILTER = 0.5  # low-pass of the deployed node
LENGTH, WIDTH = 0.35, 0.17  # half footprint of the body, m
STAND, ODIN_Z = 0.302, 0.6265  # trunk and Odin height above the ground, m
STATE = 19  # velocity 3, rates 3, gravity 3, last action 3, goal direction 3 and log distance, goal heading sin, cos, given
HISTORY = 24  # motion steps kept for delayed images, odometry and commands
FALL = 0.25
STRAY = 0.5  # cost per metre walked without getting closer along the route
SCALE = 0.1  # keeps returns near 10, otherwise the value function becomes unstable
RESPONSE = json.loads((Path(__file__).parent / "response.json").read_text())


def turn(p: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Rotate planar vectors (n, ..., 2) by yaw (n,)."""
    c, s = yaw.cos(), yaw.sin()
    while c.dim() < p.dim() - 1:
        c, s = c[..., None], s[..., None]
    return torch.stack([c * p[..., 0] - s * p[..., 1], s * p[..., 0] + c * p[..., 1]], -1)


def wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(a.sin(), a.cos())


def attitude(yaw: torch.Tensor, pitch: torch.Tensor, roll: torch.Tensor) -> torch.Tensor:
    """Body to world rotation, z-y-x order."""
    cy, sy, cp, sp, cr, sr = yaw.cos(), yaw.sin(), pitch.cos(), pitch.sin(), roll.cos(), roll.sin()
    return torch.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr, sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr, -sp, cp * sr, cp * cr], -1).view(-1, 3, 3)


class Go2World:
    """Vector environment with the interface expected by the SRU fork of rsl_rl."""

    def __init__(self, world: World, n: int, encode_depth, encode_height, seed: int = 0):
        self.world, self.num_envs, self.device = world, n, world.device
        self.encode_depth, self.encode_height = encode_depth, encode_height
        self.num_actions, self.max_episode_length = 3, int(EPISODE_S / (DT * SUBSTEPS))
        self.cfg, self.unwrapped, self.extras = SimpleNamespace(), self, {}
        torch.manual_seed(seed)
        z = lambda *k: torch.zeros(n, *k, device=self.device)
        self.scene, self.pair, self.episode_length_buf = z().long(), z().long(), z().long()
        self.pos, self.yaw, self.ground, self.vel, self.sway = z(2), z(), z(), z(3), z(6)
        self.goal, self.goal_yaw, self.has_yaw, self.at_goal, self.hint = z(3), z(), z(), z(), z()
        self.raw, self.last, self.cmd = z(3), z(3), z(3)
        self.touching, self.frozen, self.drive_on, self.peak, self.left = z(), z(), z(), z(), z()
        self.par: Dict[str, torch.Tensor] = {}
        self.hist = z(HISTORY, 12)  # x, y, z, yaw, pitch, roll, vx, vy, wz, command
        self.noise, self.noise_mirrored = sensor.Noise(n, self.device), sensor.Noise(n, self.device)
        self.rays = sensor.rays(self.device)
        self.mount = torch.tensor(sensor.MOUNT_P, device=self.device)
        self.limit = torch.tensor(LIMIT, device=self.device)
        a, b = torch.linspace(-1, 1, 11, device=self.device), torch.linspace(-1, 1, 6, device=self.device)
        rim = [torch.stack([a * LENGTH, 0 * a + s * WIDTH], -1) for s in (-1, 1)] + [torch.stack([0 * b + s * LENGTH, b * WIDTH], -1) for s in (-1, 1)]
        self.rim = torch.cat(rim)
        g = torch.linspace(-5, 5, 51, device=self.device)
        self.grid = torch.stack(torch.meshgrid(g, g, indexing="xy"), -1).view(-1, 2)  # x runs fastest, as in GridPatternCfg
        self.log: Dict[str, torch.Tensor] = {}
        self.recent = torch.full((len(KINDS), 400), -1.0, device=self.device)
        self.shut = KINDS.index("sealed")
        self.slot = torch.zeros(len(KINDS), dtype=torch.long)
        self._reset(torch.arange(n, device=self.device))

    # ------------------------------------------------------------------ episode
    def _reset(self, ids: torch.Tensor) -> None:
        n, d, w = len(ids), self.device, self.world
        u = lambda lo, hi, *k: lo + (hi - lo) * torch.rand(n, *k, device=d)
        s = torch.randint(w.n, (n,), device=d)
        k = torch.randint(w.pairs.shape[1], (n,), device=d) * (torch.rand(n, device=d) < 0.7)  # pair 0 is the designed route
        row = w.pairs[s, k]
        self.pair[ids] = k
        self.scene[ids], self.pos[ids], self.ground[ids] = s, row[:, :2], row[:, 2]
        self.goal[ids], self.yaw[ids] = row[:, 3:6], row[:, 6] + u(-0.1, 0.1)
        # Go2: goals often come without a height. The node then uses the height the robot has at that moment.
        self.hint[ids] = torch.where(u(0, 1) < 0.5, row[:, 5], row[:, 2])
        self.goal_yaw[ids], self.has_yaw[ids] = u(-math.pi, math.pi), (u(0, 1) < 0.5).float()
        for k in ("vel", "sway", "raw", "last", "cmd", "at_goal", "touching", "drive_on", "peak"):
            getattr(self, k)[ids] = 0.0
        self.episode_length_buf[ids] = 0
        r = RESPONSE
        draw = dict(
            gain=torch.stack([u(*r["gain"][k]) for k in ("vx", "vy", "wz")], 1),
            tau=torch.stack([u(*r["tau"][k]) for k in ("vx", "vy", "wz")], 1),
            crab=u(-r["crab"], r["crab"]), veer=u(-r["veer"], r["veer"]),
            turn_slip=u(-r["turn_slip"], r["turn_slip"]), side_push=u(-r["side_push"], r["side_push"]), side_turn=u(-r["side_turn"], r["side_turn"]),
            lag_cmd=u(*r["lag_cmd"]), lag_odom=u(*r["lag_odom"]), lag_image=u(*r["lag_image"]),
            shake=u(0.4, 1.3), lever=u(0.0, 0.2), climb=u(0.5, 1.0),
            tilt=torch.randn(n, 3, device=d) * 0.013, offset=torch.randn(n, 3, device=d) * 0.01,
            freeze_at=torch.where(u(0, 1) < 0.08, u(0, 200), 1e6), freeze_for=u(5, 75), grow=u(0.0, 0.04),
        )
        for k, v in draw.items():
            self.par.setdefault(k, torch.zeros(self.num_envs, *v.shape[1:], device=d))[ids] = v
        self.noise.resample(ids)
        self.start_gap = self.start_gap if hasattr(self, "start_gap") else torch.zeros(self.num_envs, device=d)
        self.start_gap[ids] = row[:, 7]
        self.hist[ids] = self._pose()[ids][:, None]
        self.left[ids] = self.world.way(self.scene, self.pair, self.pos)[ids]

    def _pose(self) -> torch.Tensor:
        """Current history row. The body follows the floor under the front and rear legs."""
        reach = torch.tensor([[0.19, 0.0], [-0.19, 0.0]], device=self.device)
        z = self.world.height(self.scene, self.pos[:, None] + turn(reach.expand(self.num_envs, 2, 2), self.yaw))
        z = z.clamp(self.ground[:, None] - FALL, self.ground[:, None] + FALL)
        pitch = -torch.atan2(z[:, 0] - z[:, 1], torch.tensor(0.38, device=self.device))
        q = self.par["shake"][:, None] * self.sway
        return torch.cat([self.pos, (z.mean(1) + 0.01 * q[:, 3])[:, None], (self.yaw + 0.01 * q[:, 5])[:, None], (pitch + q[:, 4])[:, None], q[:, 5:6], self.vel + q[:, :3], self.cmd], 1)

    def _past(self, lag: torch.Tensor) -> torch.Tensor:
        """History row `lag` seconds ago."""
        k = (lag / DT).round().long().clamp(0, HISTORY - 1)
        return self.hist[torch.arange(self.num_envs, device=self.device), k]

    # ------------------------------------------------------------------ motion
    def _movers(self, lag: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Bounds (n, 2, 3) of the moving boxes."""
        m = self.world.movers[self.scene]
        t = self.clock[:, None] - (0 if lag is None else lag[:, None])
        speed = m[..., 6:8].norm(dim=-1).clamp_min(1e-3)
        go = (t - m[..., 8]).clamp_min(0).minimum(m[..., 9] / speed)
        shift = torch.cat([m[..., 6:8] * go[..., None], torch.zeros_like(go)[..., None]], -1)
        away = (m[..., 10:] == 0) * 500.0
        return m[..., :3] + shift + away, m[..., 3:6] + shift + away

    @property
    def clock(self) -> torch.Tensor:
        return self.episode_length_buf * DT * SUBSTEPS + self.tick

    tick = 0.0
    both_sides = False  # append the mirrored view, used by mirror.py

    def _blocked(self, pos: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
        rim = self.rim[None] * (1 + self.par["grow"][:, None, None] / 0.2)
        p = pos[:, None] + turn(rim.expand(self.num_envs, -1, -1), yaw)
        hit = self.world.hits(self.scene, p, self.ground).any(1)
        lo, hi = self._movers()
        inside = (p[:, :, None] > lo[:, None, :, :2] - 0.02) & (p[:, :, None] < hi[:, None, :, :2] + 0.02)
        return hit | inside.all(-1).flatten(1).any(1)

    def _advance(self, fresh: torch.Tensor) -> None:
        """One 50 ms motion step towards the delayed command."""
        q = self.par
        self.sway = 0.72 * self.sway + 0.69 * torch.randn_like(self.sway) * torch.tensor(RESPONSE["sway"], device=self.device) * (0.15 + self.vel.norm(dim=1, keepdim=True).clamp(max=1.0))
        self.cmd = fresh
        u = self._past(q["lag_cmd"])[:, 9:]
        want = u * q["gain"]
        want = torch.stack([want[:, 0] + q["side_push"] * want[:, 1], want[:, 1] + q["crab"] * want[:, 0] + q["turn_slip"] * want[:, 2], want[:, 2] + q["veer"] * want[:, 0] + q["side_turn"] * want[:, 1]], 1)
        front = self.world.height(self.scene, self.pos[:, None] + turn(torch.tensor([[[0.3, 0.0]]], device=self.device).expand(self.num_envs, 1, 2), self.yaw))[:, 0]
        want[:, 0] *= torch.where((front - self.ground).abs() > 0.03, q["climb"], 1.0)
        want *= (self.frozen <= 0)[:, None]
        self.vel += (want - self.vel) * (DT / (q["tau"] + DT))
        step = turn(self.vel[:, :2] * DT, self.yaw)
        pos, yaw = self.pos + step, self.yaw + self.vel[:, 2] * DT
        bad = self._blocked(pos, yaw)
        only_turn = bad & ~self._blocked(self.pos, yaw)
        only_move = bad & ~only_turn & ~self._blocked(pos, self.yaw)
        self.pos = torch.where((~bad | only_move)[:, None], pos, self.pos)
        self.yaw = torch.where(~bad | only_turn, yaw, self.yaw)
        self.impact = torch.where(bad, torch.maximum(self.impact, self.vel[:, :2].norm(dim=1) + 0.2 * self.vel[:, 2].abs()), self.impact)
        self.touching = torch.where(bad, self.touching + DT, 0.0)
        self.vel[bad, :2] *= 0.3
        z = self.world.height(self.scene, self.pos[:, None])[:, 0]
        self.fell |= z < self.ground - FALL
        self.ground = z
        self.hist = torch.cat([self._pose()[:, None], self.hist[:, :-1]], 1)

    def step(self, actions: torch.Tensor):
        self.last, self.raw = self.raw, actions.detach().clone()
        want = actions.tanh() * self.limit
        self.frozen = torch.where((self.episode_length_buf >= self.par["freeze_at"]) & (self.episode_length_buf < self.par["freeze_at"] + self.par["freeze_for"]), 1.0, 0.0)
        cmd = FILTER * want + (1 - FILTER) * self.cmd
        self.impact, self.fell = torch.zeros(self.num_envs, device=self.device), torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        before = self.pos.clone()
        for k in range(SUBSTEPS):
            self.tick = (k + 1) * DT
            self._advance(cmd)
        self.tick = 0.0
        self.episode_length_buf += 1
        self.moved = (self.pos - before).norm(dim=1) / (DT * SUBSTEPS)
        obs = self._observe()
        reward, dead, late = self._judge()
        done = dead | late
        self.extras = {"time_outs": late & ~dead & ~self.finished, "log": self._stats(done, dead)}
        if done.any():
            ids = done.nonzero()[:, 0]
            self._reset(ids)
            obs = self._observe()
        self.extras["observations"] = obs
        return obs["policy"], reward, done.long(), self.extras

    # ------------------------------------------------------------------ observations
    def _state(self, row: torch.Tensor, noisy: bool) -> torch.Tensor:
        """State vector as the deployed node builds it from Odin odometry."""
        lever = self.par["lever"]
        R = attitude(row[:, 3], row[:, 4], row[:, 5])
        here = row[:, :2] + turn(torch.stack([lever, 0 * lever], 1), row[:, 3])
        gap = torch.cat([self.goal[:, :2] - here, ((self.hint if noisy else self.goal[:, 2]) - row[:, 2])[:, None]], 1)
        vec = (R * gap[:, :, None]).sum(1)
        dist = vec.norm(dim=1, keepdim=True).clamp_min(1e-6)
        v = torch.stack([row[:, 6], row[:, 7] + lever * row[:, 8], torch.zeros_like(lever)], 1)
        w = torch.stack([torch.zeros_like(lever), torch.zeros_like(lever), row[:, 8]], 1)
        g = -R[:, 2]
        away = wrap(self.goal_yaw - row[:, 3])
        heading = torch.stack([away.sin() * self.has_yaw, away.cos() * self.has_yaw, self.has_yaw], 1)
        if noisy:
            v, w = v + torch.randn_like(v) * torch.tensor([0.06, 0.06, 0.10], device=self.device), w + torch.randn_like(w) * torch.tensor([0.25, 0.25, 0.08], device=self.device)
            g = g + torch.randn_like(g) * 0.01
        return torch.cat([v, w, g, self.raw, vec / dist, dist.log1p(), heading], 1)

    def depth(self, row: torch.Tensor, lag: torch.Tensor, exact: bool = False, mirrored: bool = False) -> torch.Tensor:
        """Pooled 40x64 depth image seen from a history row. `mirrored` is the view in the left-right mirrored world."""
        side = torch.tensor([1.0, -1.0 if mirrored else 1.0, 1.0], device=self.device)
        R = attitude(row[:, 3], row[:, 4], row[:, 5])
        if not exact:
            t = self.par["tilt"]
            R = R @ attitude(t[:, 0], t[:, 1], t[:, 2])
        trunk = torch.cat([row[:, :2], row[:, 2:3] + STAND], 1)
        arm = self.mount + (0 if exact else self.par["offset"])
        origin = trunk + (R * (arm * side).expand(self.num_envs, 3)[:, None]).sum(-1)
        rays = (self.rays * side)[None] @ R.transpose(1, 2)
        t = self.world.cast(self.scene, origin, rays, 14.0)
        lo, hi = self._movers(lag)
        return sensor.pool(cast_boxes(t, origin, rays, lo, hi))

    def _scan(self) -> torch.Tensor:
        """Noise-free 10 m x 10 m height scan around the robot, for the critic only."""
        p = self.pos[:, None] + turn(self.grid.expand(self.num_envs, -1, -1), self.yaw)
        h = self.world.height(self.scene, p, "top")
        lo, hi = self._movers()
        for m in range(2):
            on = ((p > lo[:, m, None, :2]) & (p < hi[:, m, None, :2])).all(-1)
            h = torch.where(on, hi[:, m, None, 2], h)
        h = torch.where(p.abs().amax(-1) > self.world.room[self.scene][:, None], 3.0, h)
        return (self.ground[:, None] + STAND - h - 0.5).clamp(-5, 5).view(-1, 51, 51)

    @torch.no_grad()
    def _observe(self) -> Dict[str, torch.Tensor]:
        lag = self.par["lag_image"] + 0.1 * torch.rand(self.num_envs, device=self.device)  # camera period
        self.image = self.depth(self._past(lag), lag)
        clean = self.encode_depth(self.image)
        seen = self.encode_depth(self.noise(self.image))
        height = self.encode_height(self._scan())
        time = (self.episode_length_buf / self.max_episode_length)[:, None]
        policy = torch.cat([self._state(self._past(self.par["lag_odom"]), True), seen], 1)
        if self.both_sides:
            self.noise_mirrored.level = self.noise.level
            policy = torch.cat([policy, self.encode_depth(self.noise_mirrored(self.depth(self._past(lag), lag, mirrored=True)))], 1)
        exact = self._state(self.hist[:, 0], False)
        exact[:, 2:5] = self._guide()  # these entries are always zero for the critic
        critic = torch.cat([exact, time, height, clean], 1)
        return {"policy": policy, "critic": critic}

    def _guide(self) -> torch.Tensor:
        """Remaining walking distance and its downhill direction in the body frame. Critic only."""
        w, h = self.world, 0.15
        at = lambda dx, dy: w.way(self.scene, self.pair, self.pos + torch.tensor([dx, dy], device=self.device))
        slope = -torch.stack([at(h, 0.0) - at(-h, 0.0), at(0.0, h) - at(0.0, -h)], 1)
        slope = turn(slope / slope.norm(dim=1, keepdim=True).clamp_min(1e-3), -self.yaw)
        return torch.cat([at(0.0, 0.0).log1p()[:, None], slope], 1)

    def get_observations(self):
        obs = self._observe()
        return obs["policy"], {"observations": obs}

    def reset(self):
        self._reset(torch.arange(self.num_envs, device=self.device))
        return self.get_observations()

    # ------------------------------------------------------------------ rewards
    def _judge(self):
        dt = DT * SUBSTEPS
        here = self.pos + turn(torch.stack([self.par["lever"], 0 * self.yaw], 1), self.yaw)
        gap = (self.goal[:, :2] - here).norm(dim=1)
        level = (self.goal[:, 2] - self.ground).abs() < 0.12
        near = (gap < 0.5) & level
        self.at_goal = torch.where(near | (self.at_goal > 0), self.at_goal + 1, 0.0)
        # The paper pays at the end of the episode, after arrival, or in a random 1 % of the steps. The random
        # part is replaced by its mean, which has the same expectation and less variance.
        stay = 20 + 15 * self.has_yaw
        on = torch.where((self.at_goal > 0) | (self.episode_length_buf > self.max_episode_length - stay), 1.0, 0.01)
        full = (gap.square() + (self.goal[:, 2] - self.ground).square()).sqrt()
        soft, tight = 0.25 / (1 + (full / 2.5).square()), 1.5 * level / (1 + (gap / 0.25).square()) / 0.1
        away = wrap(self.goal_yaw - self.yaw).abs()
        align = self.has_yaw * (gap < 1.0) * (4.0 / (1 + away.square()) + 8.0 / (1 + (away / 0.2).square()))  # Go2: heading at the goal
        # Go2: do not stand still or walk backwards when the way ahead is clear.
        clear = self._clear_ahead() & (gap > 1.0) & (self.frozen <= 0) & (self.episode_length_buf > 5)
        toward = turn((self.goal[:, :2] - here) / gap[:, None].clamp_min(1e-3), -self.yaw)[:, 0]
        idle = clear * (toward > 0.7) * (1 - self.vel[:, 0] / 0.5).clamp(0, 1.5)
        # Go2: distance gained along the walkable route, so detours and stairs are found without luck.
        left = self.world.way(self.scene, self.pair, self.pos)
        gain, self.left = (self.left - left).clamp(-1, 1), left
        # Go2: smooth commands. Differences are taken after tanh, where they reach the legs.
        now, old = self.raw.tanh(), self.last.tanh()
        rate = (now - old).abs().sum(1)
        excess = (self.raw.abs() - torch.tensor([1.2, 0.8, 0.8], device=self.device)).clamp_min(0).square().sum(1)
        blind = (-self.vel[:, 0] - 0.3).clamp_min(0)  # Go2: no camera at the back, slow reversing stays free
        hurt = (self.impact > 0) * (0.5 + 2.0 * self.impact)  # Go2: touching costs, but may be recovered from
        crash = (self.impact > 0.75) | (self.touching > 1.5)
        parts = dict(
            goal=on * (soft + tight + align), route=2.0 * gain / dt * (self.at_goal == 0), stray=-STRAY * (self.moved - gain.clamp_min(0) / dt).clamp_min(0) * (self.at_goal == 0), idle=-0.5 * idle, touch=-8.0 * hurt, crash=-100.0 * crash, fell=-30.0 * (self.fell & ~crash),
            blind=-3.0 * blind, side=-0.25 * now[:, 1].abs(), turn=-0.3 * now[:, 2].abs(), rate=-0.15 * rate, excess=-0.4 * excess,
        )
        for k, v in parts.items():
            self.log["Reward/" + k] = v.mean() * dt
        # Go2: a finished goal ends the task instead of being bootstrapped, which keeps the values bounded.
        closed = self.world.kind[self.scene] == self.shut
        self.finished = self.at_goal > stay
        late = (self.episode_length_buf >= self.max_episode_length) | self.finished
        calm = closed & (self.episode_length_buf >= self.max_episode_length) & (self.vel[:, :2].norm(dim=1) < 0.15)
        self.success = ((self.at_goal > 0) & (gap < 0.5)) | calm
        self.touched = self.par.setdefault("touched", torch.zeros(self.num_envs, device=self.device))
        self.touched[self.impact > 0] = 1.0
        self.gap, self.away, self.idle = gap, away, clear * (toward > 0.7) * (self.vel[:, 0] < 0.3)
        self.clear = clear * (toward > 0.7)
        return SCALE * sum(parts.values()) * dt, crash | self.fell, late

    def _clear_ahead(self, reach: float = 3.0) -> torch.Tensor:
        """No obstacle in a 0.7 m wide strip ahead of the robot."""
        x, y = torch.linspace(0.45, reach, 18, device=self.device), torch.linspace(-0.35, 0.35, 7, device=self.device)
        strip = torch.stack(torch.meshgrid(x, y, indexing="ij"), -1).view(-1, 2)
        p = self.pos[:, None] + turn(strip.expand(self.num_envs, -1, -1), self.yaw)
        lo, hi = self._movers()
        moving = ((p[:, :, None] > lo[:, None, :, :2] - 0.3) & (p[:, :, None] < hi[:, None, :, :2] + 0.3)).all(-1).flatten(1).any(1)
        return ~self.world.hits(self.scene, p, self.ground).any(1) & ~moving

    def _stats(self, done: torch.Tensor, dead: torch.Tensor) -> Dict[str, torch.Tensor]:
        ids = done.nonzero()[:, 0]
        if len(ids):
            kind, won = self.world.kind[self.scene[ids]], self.success[ids] & ~dead[ids]
            clean = won & (self.touched[ids] == 0)
            for k in range(len(KINDS)):
                v = won[kind == k].float()
                at = (int(self.slot[k]) + torch.arange(len(v), device=self.device)) % 400
                self.recent[k, at] = v
                self.slot[k] += len(v)
            self.log.update({"Episode/success": won.float().mean(), "Episode/clean": clean.float().mean(), "Episode/crash": dead[ids].float().mean(), "Episode/end_gap": self.gap[ids][won].mean() if won.any() else self.gap[ids].mean() * 0})
            yawed = won & (self.has_yaw[ids] > 0)
            if yawed.any():
                self.log["Episode/yaw_error_deg"] = self.away[ids][yawed].mean() * 57.3
            self.touched[ids] = 0
        for k, name in enumerate(KINDS):
            seen = self.recent[k] >= 0
            if seen.any():
                self.log["Success/" + name] = self.recent[k][seen].mean()
        self.log["Success/all"] = self.recent[self.recent >= 0].mean() if (self.recent >= 0).any() else self.recent.sum() * 0
        self.log["Behaviour/idle_when_clear"] = self.idle.sum() / self.clear.sum().clamp_min(1)
        self.log["Behaviour/speed"] = self.moved.mean()
        self.log["Behaviour/command_change"] = (self.raw.tanh() - self.last.tanh()).abs().mean()
        self.log["Behaviour/turning"] = self.raw[:, 2].tanh().abs().mean()
        return dict(self.log)

    def close(self) -> None:
        pass


from scenes import MIX  # noqa: E402

KINDS = list(MIX)
