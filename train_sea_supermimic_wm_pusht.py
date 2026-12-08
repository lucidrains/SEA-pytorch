# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "SEA-pytorch",
#   "supermimic-pytorch",
#   "memmap-replay-buffer>=0.3.0",
#   "mean-conc-beta>=0.2.11",
#   "x-mlps-pytorch>=0.6.14",
#   "ema-pytorch>=0.8.3",
#   "einx>=0.4.0",
#   "einops>=0.8.1",
#   "torch-einops-utils>=0.2.9",
#   "fire",
#   "matplotlib",
#   "imageio[ffmpeg]",
#   "pillow",
#   "mani-skill==3.0.1",
#   "sapien==3.0.3",
#   "pin",
# ]
# [tool.uv.sources]
# SEA-pytorch = { path = ".", editable = true }
# supermimic-pytorch = { path = "../supermimic-pytorch", editable = true }
# ///

from __future__ import annotations

# Scaling Empowered Agents (SEA, arXiv:2610.13002) with SuperMimic on PushT 2D & 3D (ManiSkill PushT-v1)
#   uv run train_sea_supermimic_wm_pusht.py            (2D PushT, full SEA vs Without-Empowerment benchmark)
#   uv run train_sea_supermimic_wm_pusht.py --pusht3d  (3D ManiSkill PushT-v1, full benchmark)
#   subcommands: run, train, pretrain_no_emp, task, compare

import os
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

from collections import deque
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import sys
import tempfile
import time

import fire
import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import torch
from torch import nn, arange, cat, stack, tensor, Tensor
from torch.nn import Linear, Module, ModuleList, Sequential, SiLU, init
import torch.nn.functional as F
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

import einx
from einops import pack, rearrange, repeat, unpack
from mean_conc_beta import Beta as MeanConcBeta
from memmap_replay_buffer import ReplayBuffer
from torch_einops_utils import batched_index_select, device_dtype as dd, exclusive_cumprod, frozen, temp_eval, trainable_parameters
from x_mlps_pytorch.normed_mlp import MLP as NormedMLP

from SEA_pytorch import CEMPlanner, SkillClassifier, StateCompressor, effective_reward, estimate_empowerment, sample_skills, sample_truncated_geometric
from supermimic_pytorch import Critic, SuperMimic, WorldModel, WorldModelEnsemble, WorldModelTrainer

# constants

GOAL_TH_2D = math.pi / 4.
GOAL_COM_2D = (256. - 45. * math.sin(GOAL_TH_2D), 256. + 45. * math.cos(GOAL_TH_2D))
WM_FIT_FIELDS = ('state', 'action', 'next_state', 'contacts')

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def l2norm(t: Tensor, dim: int = -1) -> Tensor:
    return F.normalize(t, dim = dim)

def resolve_env(env: str, pusht3d: bool) -> str:
    return 'pusht3d' if pusht3d else env

def video_paths(prefix: Path) -> tuple[Path, Path, Path]:
    return prefix.with_name(prefix.name + '_final.png'), prefix.with_suffix('.gif'), prefix.with_suffix('.mp4')

def default_run_paths(env_name: str) -> dict[str, str]:
    is_3d = env_name == 'pusht3d'
    tag = '_pusht3d' if is_3d else ''
    return dict(
        stage1_sea = f'runs/sea_{"pusht3d" if is_3d else "pusht"}_supermimic_state',
        stage1_no_emp = f'runs/no_emp_pretrain_{"pusht3d" if is_3d else "state"}',
        task_emp = f'runs/sea_supermimic{tag}_sparse_emp',
        task_no_emp = f'runs/sea_supermimic{tag}_sparse_no_emp',
        compare_png = f'runs/sea_supermimic{tag}_sparse_comparison.png',
        root = f'runs/sea_supermimic{tag}'
    )

def wm_fields(state_dim: int, action_dim: int, *, with_task: bool = False) -> dict:
    fields = dict(state = ('float', state_dim), action = ('float', action_dim), next_state = ('float', state_dim), contacts = ('float', 1), has_moved = ('bool', (), False))
    if with_task:
        fields.update(reward = ('float', ()), done = ('float', ()))
    return fields

def ridge_r2(x: Tensor, y: Tensor) -> float:
    x, y = x.detach().cpu().double(), y.detach().cpu().double()
    xa = cat((x, torch.ones(x.shape[0], 1, dtype = torch.float64)), dim = -1)
    reg = 1e-3 * torch.eye(xa.shape[1], dtype = torch.float64)
    reg[-1, -1] = 0.
    w = torch.linalg.solve(xa.T @ xa + reg, xa.T @ y)
    return float(1. - (y - xa @ w).square().sum().item() / ((y - y.mean(dim = 0, keepdim = True)).square().sum().item() + 1e-12))

def get_device(device: str = 'auto') -> torch.device:
    if device != 'auto':
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

def step_opt(opt, loss: Tensor, params, *, clip: float | None = 1., sch = None):
    opt.zero_grad()
    loss.backward()
    if exists(clip):
        nn.utils.clip_grad_norm_(params, clip)
    opt.step()
    if exists(sch):
        sch.step()

def make_buffer(path: Path, max_eps: int, max_t: int, fields: dict, meta_fields: dict | None = None) -> ReplayBuffer:
    return ReplayBuffer(
        path, max_episodes = max_eps, max_timesteps = max_t, fields = fields, meta_fields = meta_fields,
        circular = True, overwrite = True, track_write_step = True, flush_every_store_step = max_t
    )

def sample_buf(buf: ReplayBuffer, batch_size: int, device: torch.device, *, to_named_tuple = True, **kw):
    return buf.sample(batch_size, fallback_on_empty = True, to_named_tuple = to_named_tuple, device = device, **kw)

def store_episodes(buf: ReplayBuffer, states: Tensor, actions: Tensor, *, step_fields: dict[str, Tensor], meta: dict | None = None):
    with buf.batched_episode(batch_size = actions.shape[0], **(meta or {})):
        for t in range(actions.shape[1]):
            buf.store_batch(state = states[:, t], action = actions[:, t], next_state = states[:, t + 1], **{k: v[:, t] for k, v in step_fields.items()})

def fit_wm(trainer: WorldModelTrainer, buf: ReplayBuffer, steps: int, *, batch_size: int, horizon: int, mixture: list, device: torch.device):
    if steps > 0:
        trainer.fit(buf, steps, batch_size = batch_size, horizon = horizon, fields = WM_FIT_FIELDS, sample_kwargs = dict(mixture = mixture, fallback_on_empty = True), device = device)

def make_supermimic(actor: Module, world_model: Module, critic: Module, device: torch.device, **kw) -> SuperMimic:
    return SuperMimic(
        actor = actor, world_model = world_model, critic = critic,
        structured_critic = True, use_ema_critic = True, critic_ema_decay = 0.98,
        use_median_grad_clip = True, median_grad_clip_mult = 10., **kw
    ).to(device)

def update_critic(sm: SuperMimic, critic: Module, opt, states: Tensor, rewards: Tensor, **kw):
    step_opt(opt, sm.critic_loss(states, rewards, lam = 0.95, **kw), trainable_parameters(critic))
    sm.update_ema()

@contextmanager
def open_run(env_name: str, out_dir: str, device: str, seed: int, *, backend = None, **backend_kw):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = get_device(device)
    out_path = Path(out_dir)
    out_path.mkdir(parents = True, exist_ok = True)

    owns_backend = not exists(backend)
    if owns_backend:
        backend = make_backend(env_name, **backend_kw)
    try:
        yield dev, backend, out_path
    finally:
        if owns_backend:
            backend.close()

# environments & backends (2D Faster PushT & 3D ManiSkill PushT-v1)

@dataclass(frozen = True)
class EnvSpec:
    name: str
    title: str
    state_dim: int
    action_dim: int
    dist_unit: str
    dist_scale: float
    blk_xy_slice: slice
    blk_rot_slice: slice
    agent_xy_slice: slice
    touch_disp_thresh: float
    stag_thresh: float
    rand_hold: int
    pot_k: int
    win_cov: float = 0.85
    num_envs: int = 64
    rounds: int = 120
    skill_len: int = 50
    max_switch_steps: int = 20
    comp_warmup_eps: int = 768
    eval_tasks: int = 40
    cold_start_eps: int = 256
    stage1_hidden: int = 128
    stage2_hidden: int = 192
    wm_hidden: int = 256
    cem_horizon: int = 10
    bptt_horizon: int = 18
    stage2_wm_updates: int = 16
    stage2_wm_lr: float = 1e-4
    unc_weight: float = 0.08

SPEC_2D = EnvSpec(
    name = 'pusht2d', title = 'PushT', state_dim = 8, action_dim = 2, dist_unit = 'px', dist_scale = 256.,
    blk_xy_slice = slice(2, 4), blk_rot_slice = slice(4, 6), agent_xy_slice = slice(0, 2),
    touch_disp_thresh = 5., stag_thresh = 0.035, rand_hold = 4, pot_k = 8
)

SPEC_3D = EnvSpec(
    name = 'pusht3d', title = 'PushT3D (ManiSkill Panda)', state_dim = 21, action_dim = 3, dist_unit = 'cm', dist_scale = 35.,
    blk_xy_slice = slice(3, 5), blk_rot_slice = slice(5, 7), agent_xy_slice = slice(0, 2),
    touch_disp_thresh = 1., stag_thresh = 0.05, rand_hold = 6, pot_k = 10,
    num_envs = 32, rounds = 100, skill_len = 45, max_switch_steps = 25, comp_warmup_eps = 256,
    eval_tasks = 32, cold_start_eps = 160, stage1_hidden = 192, stage2_hidden = 256,
    cem_horizon = 8, bptt_horizon = 10, stage2_wm_updates = 48, stage2_wm_lr = 3e-4, unc_weight = 0.25
)

class RawPushTEnv:
    """Task-blind Faster PushT exposing raw 8D state [agent_xy, block_com_xy, cos, sin, agent_vel]."""

    def __init__(self, fp_mod, num_envs: int, *, step_scale: float = 40., seed: int | None = None, env_device: str = 'cpu'):
        self.num_envs = num_envs
        self.step_scale = step_scale
        self.env = fp_mod.PushTEnv(
            num_envs = num_envs, obs_type = 'state', max_episode_steps = 1000, auto_reset = False,
            solver = 'jacobi', solver_iterations = 4, seed = seed, device = str(env_device)
        )

    def raw_state(self) -> Tensor:
        env, th = self.env, self.env.block_theta
        return cat((env.agent_pos / 256. - 1., env._cog() / 256. - 1., rearrange(th.cos(), 'b -> b 1'), rearrange(th.sin(), 'b -> b 1'), env.agent_vel / 256.), dim = -1)

    @torch.no_grad()
    def reset(self, seed: int | None = None, reset_to_state: np.ndarray | None = None):
        self.env.reset(seed = seed, options = {'reset_to_state': reset_to_state} if exists(reset_to_state) else None)

    @torch.no_grad()
    def step(self, action: Tensor):
        action = action.to(**dd(self.env.agent_pos)).clamp(-1., 1.)
        self.env.step((self.env.agent_pos + action * self.step_scale).clamp(18., 494.))

    @torch.no_grad()
    def rollout(self, steps: int, action_fn: Callable[[int, Tensor], Tensor]) -> tuple[Tensor, Tensor]:
        obs, act = torch.empty(self.num_envs, steps + 1, 8), torch.empty(self.num_envs, steps, 2)
        state = self.raw_state()
        obs[:, 0] = state.cpu()
        for t in range(steps):
            action = action_fn(t, state)
            self.step(action)
            state = self.raw_state()
            act[:, t], obs[:, t + 1] = action.cpu(), state.cpu()
        return obs, act

def build_docking_tasks_2d(num_tasks: int = 40, seed: int = 2025) -> np.ndarray:
    rng, goal_com, states = np.random.default_rng(seed), np.array(GOAL_COM_2D, dtype = np.float64), []
    for i in range(num_tasks):
        ang = (2. * math.pi * i / num_tasks) + rng.uniform(-0.18, 0.18)
        cog = np.clip(goal_com + rng.uniform(45., 135.) * np.array([math.cos(ang), math.sin(ang)]), 130., 382.)
        theta = GOAL_TH_2D + rng.uniform(-1.35, 1.35)
        pos = cog - np.array([-45. * math.sin(theta), 45. * math.cos(theta)])
        jitter = rng.uniform(-0.55, 0.55) if i % 2 == 0 else rng.uniform(-1.6, 1.6)
        ag_ang = math.atan2(goal_com[1] - cog[1], goal_com[0] - cog[0]) + math.pi + jitter
        agent = np.clip(cog + rng.uniform(72., 110.) * np.array([math.cos(ag_ang), math.sin(ag_ang)]), 40., 472.)
        states.append([agent[0], agent[1], pos[0], pos[1], theta])
    return np.asarray(states, dtype = np.float32)

@torch.no_grad()
def build_heldout_push_tasks_2d(fp_mod, *, num_tasks: int = 64, rollout_len: int = 16, step_scale: float = 40., seed: int = 999) -> dict:
    rng = np.random.default_rng(seed)
    cog = rng.uniform(155., 355., size = (num_tasks, 2))
    theta, phi = rng.uniform(-math.pi, math.pi, size = num_tasks), rng.uniform(-math.pi, math.pi, size = num_tasks)
    pos = cog - np.stack((-45. * np.sin(theta), 45. * np.cos(theta)), axis = -1)
    agent = np.clip(cog - rng.uniform(68., 100., size = (num_tasks, 1)) * np.stack((np.cos(phi), np.sin(phi)), axis = -1), 40., 472.)

    env = RawPushTEnv(fp_mod, num_tasks, step_scale = step_scale, seed = seed)
    env.reset(seed = seed, reset_to_state = np.concatenate((agent, pos, rearrange(theta, 'b -> b 1')), axis = -1).astype(np.float32))

    phi_t, curve = tensor(phi, dtype = torch.float32), tensor(rng.uniform(-0.35, 0.35, size = (num_tasks, 1)), dtype = torch.float32)
    push_vec, perp_vec = stack((phi_t.cos(), phi_t.sin()), dim = -1), stack((-phi_t.sin(), phi_t.cos()), dim = -1)

    def push_action(t: int, _state: Tensor) -> Tensor:
        steer = l2norm(push_vec + curve * perp_vec * (t / max(1, rollout_len)))
        return ((env.env._cog() + steer * 85. - env.env.agent_pos) / step_scale).clamp(-1., 1.)

    obs, act = env.rollout(rollout_len, push_action)
    return dict(obs = obs, act = act)

class BasePushTBackend:
    spec: EnvSpec

    def __enter__(self): return self
    def __exit__(self, *_): self.close()
    def close(self): pass
    def _finish_sparse_chunk(self, _ctx) -> dict | None: return None

    def comp_lag_range(self, skill_len: int) -> tuple[int, int]:
        return max(1, int(round(0.30 * skill_len))), max(1, int(round(0.70 * skill_len)))

    def comp_rollout_len(self, skill_len: int) -> int:
        return max(60, self.comp_lag_range(skill_len)[1] + 24)

    @torch.no_grad()
    def collect_random_rollouts(self, num_episodes: int, ep_len: int, *, device: torch.device, seed: int = 0, chunk_size: int | None = None, env_device: str = 'cpu') -> tuple[Tensor, Tensor]:
        step, obs_list, act_list = default(chunk_size, self.default_chunk_size), [], []
        for got in range(0, num_episodes, step):
            batch = min(step, num_episodes - got)
            policy = ExplorePolicy(batch, self.spec.action_dim, sea_bundle = None, device = device, pot_k = 0, skill_k = 24, rand_hold = self.spec.rand_hold, seed = seed + got)
            obs, act = self.rollout_explore(batch, ep_len, lambda t, _s, _slc: policy(t), seed = seed + got, env_device = env_device)
            obs_list.append(obs)
            act_list.append(act)
        return cat(obs_list), cat(act_list)

    @torch.no_grad()
    def rollout_sparse(self, init_states: np.ndarray, policy_factory: Callable, *, device: torch.device, win_cov: float, max_steps: int, seed: int = 0, return_trajs: bool = False) -> dict:
        n, s_dim, a_dim = len(init_states), self.spec.state_dim, self.spec.action_dim
        obs_seq, act_seq = torch.empty(n, max_steps + 1, s_dim), torch.zeros(n, max_steps, a_dim)
        rew_seq, done_seq = torch.zeros(n, max_steps), torch.zeros(n, max_steps)
        lengths, max_cov, won_all = torch.full((n,), max_steps, dtype = torch.long), torch.zeros(n), torch.zeros(n, dtype = torch.bool)
        extra_chunks = []

        for start in range(0, n, self.sparse_chunk_size(n)):
            end = min(n, start + self.sparse_chunk_size(n))
            batch, chunk_slice = end - start, slice(start, end)
            ctx, state_cpu, cov = self._reset_sparse_chunk(init_states[chunk_slice], seed + start, device, return_trajs)
            action_fn = policy_factory(batch, seed + start)

            chunk_obs, chunk_act = torch.empty(batch, max_steps + 1, s_dim), torch.zeros(batch, max_steps, a_dim)
            chunk_rew, chunk_done = torch.zeros(batch, max_steps), torch.zeros(batch, max_steps)
            chunk_obs[:, 0], best_cov, won = state_cpu, cov.clone(), cov >= win_cov
            chunk_lens = torch.where(won, 0, max_steps)

            for t in range(max_steps):
                active = ~won
                if not active.any():
                    chunk_obs[:, t + 1:] = chunk_obs[:, t:t + 1]
                    break

                act_cpu = einx.where('b, b d, -> b d', active, action_fn(t, state_cpu.to(device), active.to(device), chunk_obs).detach().cpu().clamp(-1., 1.), 0.)
                state_cpu, cov = self._step_sparse_chunk(ctx, act_cpu, active, return_trajs)
                newly_won = active & (cov >= win_cov)

                chunk_act[:, t] = act_cpu
                chunk_rew[:, t] = chunk_done[:, t] = newly_won.float()
                chunk_obs[:, t + 1] = einx.where('b, b d, b d -> b d', active, state_cpu, chunk_obs[:, t])
                best_cov = torch.maximum(best_cov, torch.where(active, cov, best_cov))
                chunk_lens[newly_won] = t + 1
                won = won | newly_won

            obs_seq[chunk_slice], act_seq[chunk_slice], rew_seq[chunk_slice], done_seq[chunk_slice] = chunk_obs, chunk_act, chunk_rew, chunk_done
            lengths[chunk_slice], max_cov[chunk_slice], won_all[chunk_slice] = chunk_lens, best_cov, won
            if return_trajs:
                extra_chunks.append(self._finish_sparse_chunk(ctx))

        out = dict(
            env_steps = int(lengths.clamp(min = 1).sum().item()),
            obs_seq = obs_seq, act_seq = act_seq, rew_seq = rew_seq, done_seq = done_seq,
            lengths = lengths, max_cov = max_cov, won = won_all,
            fin_dist = self.goal_dist(obs_seq[arange(n), lengths.clamp(max = max_steps)])
        )
        if return_trajs and extra_chunks and exists(extra_chunks[0]):
            for key in extra_chunks[0]:
                out[key] = cat([c[key] for c in extra_chunks], dim = 0)
        return out

class PushT2DEnvBackend(BasePushTBackend):
    spec = SPEC_2D
    default_chunk_size = 64

    def __init__(self, x_jepa_dir: str = '../x-jepa', step_scale: float = 40.):
        resolved = str(Path(x_jepa_dir).expanduser().resolve())
        if resolved not in sys.path:
            sys.path.insert(0, resolved)
        import env_faster_pusht as fp_mod
        self.fp_mod, self.step_scale, self._envs = fp_mod, float(step_scale), {}

    def close(self): self._envs.clear()
    def sparse_chunk_size(self, n: int) -> int: return n
    def build_tasks(self, num_tasks: int, seed: int) -> np.ndarray: return build_docking_tasks_2d(num_tasks, seed)
    def build_heldout_push_tasks(self, seed: int = 999) -> dict: return build_heldout_push_tasks_2d(self.fp_mod, step_scale = self.step_scale, seed = seed)
    def eval_sea_init(self, num_skills: int): return np.tile(np.array([96., 110., 256., 211., 0.], dtype = np.float32), (num_skills, 1)), None

    def goal_dist(self, states: Tensor) -> Tensor:
        xy = (states[..., self.spec.blk_xy_slice] + 1.) * 256.
        return (xy - tensor(GOAL_COM_2D, **dd(xy))).norm(dim = -1)

    @torch.no_grad()
    def rollout_explore(self, num_envs: int, steps: int, action_fn: Callable, *, seed: int | None = None, reset_to_state: np.ndarray | None = None, env_device: str = 'cpu'):
        key = (num_envs, env_device)
        if key not in self._envs:
            self._envs[key] = RawPushTEnv(self.fp_mod, num_envs, step_scale = self.step_scale, env_device = env_device)
        env = self._envs[key]
        env.reset(seed = seed, reset_to_state = reset_to_state)
        return env.rollout(steps, lambda t, state: action_fn(t, state, slice(0, num_envs)))

    def _reset_sparse_chunk(self, init_states: np.ndarray, seed: int, device: torch.device, return_trajs: bool):
        env = RawPushTEnv(self.fp_mod, len(init_states), step_scale = self.step_scale, seed = seed, env_device = str(device))
        env.reset(seed = seed, reset_to_state = init_states)
        trajs = [(env.env.agent_pos.cpu(), env.env.block_pose.cpu())] if return_trajs else None
        return (env, trajs), env.raw_state().cpu(), self.fp_mod.coverage(env.env.block_pose).cpu()

    def _step_sparse_chunk(self, ctx, action_cpu: Tensor, _active: Tensor, return_trajs: bool):
        env, trajs = ctx
        env.step(action_cpu)
        if return_trajs:
            trajs.append((env.env.agent_pos.cpu(), env.env.block_pose.cpu()))
        return env.raw_state().cpu(), self.fp_mod.coverage(env.env.block_pose).cpu()

    def _finish_sparse_chunk(self, ctx) -> dict | None:
        _, trajs = ctx
        if not exists(trajs):
            return None
        agent_pos, block_pose = zip(*trajs)
        return dict(agent_pos = stack(agent_pos, dim = 1), block_pose = stack(block_pose, dim = 1))

    def render_rollouts(self, _init_states, res: dict, out_prefix: Path, *, title: str = '', seed: int = 0, win_cov: float = 0.85, count: int = 8):
        render_rollout_grid_2d(self.fp_mod, res, list(range(min(count, res['act_seq'].shape[0]))), out_prefix)

class PushT3DEnvBackend(BasePushTBackend):
    spec = SPEC_3D

    def __init__(self, *, num_workers: int = 8, envs_per_worker: int = 2, action_scale: tuple[float, float, float] = (0.45, 0.45, 0.05), start_mode: str = 'docking'):
        import pusht3d_env as p3d
        self.p3d, self.start_mode = p3d, start_mode
        self.action_scale = tuple(float(x) for x in action_scale)
        self.pool = p3d.PushT3DPool(num_workers = num_workers, envs_per_worker = envs_per_worker, action_scale = self.action_scale)
        self.default_chunk_size = self.pool.size
        self._seed_ctr = 0

    def close(self): self.pool.close()
    def sparse_chunk_size(self, _n: int) -> int: return self.pool.size
    def eval_sea_init(self, _num_skills: int): return None, 777
    def build_heldout_push_tasks(self, seed: int = 999) -> dict: return self.p3d.build_heldout_push_tasks_3d(self.pool, num_tasks = 48, rollout_len = 16, seed = seed)

    def build_tasks(self, num_tasks: int, seed: int) -> np.ndarray:
        builder = self.p3d.build_native_tasks_3d if self.start_mode == 'native' else self.p3d.build_docking_tasks_3d
        return builder(num_tasks = num_tasks, seed = seed)

    def goal_dist(self, states: Tensor) -> Tensor:
        return (states[..., self.spec.blk_xy_slice] - states.new_tensor(self.p3d.GOAL_NORM_XY)).norm(dim = -1) * self.spec.dist_scale

    @torch.no_grad()
    def rollout_explore(self, num_envs: int, steps: int, action_fn: Callable, *, seed: int | None = None, reset_to_state: np.ndarray | None = None, env_device: str = 'cpu'):
        base_seed = default(seed, 50_000 + self._seed_ctr * 100)
        self._seed_ctr += 1
        obs_parts, act_parts = [], []

        for start in range(0, num_envs, self.pool.size):
            end = min(num_envs, start + self.pool.size)
            batch, slc = end - start, slice(start, end)
            raw_np, _ = self.pool.reset([base_seed + start + i for i in range(batch)], reset_to_state[slc] if exists(reset_to_state) else None, compute_cov = False)

            chunk_obs, chunk_act = torch.empty(batch, steps + 1, self.spec.state_dim), torch.empty(batch, steps, self.spec.action_dim)
            state = torch.from_numpy(self.p3d.pack_state_3d(raw_np))
            chunk_obs[:, 0] = state

            for t in range(steps):
                action = action_fn(t, state, slc).detach().cpu().clamp(-1., 1.)
                raw_np, _ = self.pool.step(action.numpy(), compute_cov = False)
                state = torch.from_numpy(self.p3d.pack_state_3d(raw_np))
                chunk_act[:, t], chunk_obs[:, t + 1] = action, state

            obs_parts.append(chunk_obs)
            act_parts.append(chunk_act)
        return cat(obs_parts), cat(act_parts)

    def _reset_sparse_chunk(self, init_states: np.ndarray, seed: int, _device, _return_trajs: bool):
        raw_np, cov_np = self.pool.reset([seed + i for i in range(len(init_states))], init_states, compute_cov = True)
        return None, torch.from_numpy(self.p3d.pack_state_3d(raw_np)), torch.from_numpy(cov_np)

    def _step_sparse_chunk(self, _ctx, action_cpu: Tensor, active: Tensor, _return_trajs: bool):
        raw_np, cov_np = self.pool.step(action_cpu.numpy(), active_mask = active.numpy(), compute_cov = True)
        return torch.from_numpy(self.p3d.pack_state_3d(raw_np)), torch.from_numpy(cov_np)

    def render_rollouts(self, init_states: np.ndarray, res: dict, out_prefix: Path, *, title: str = '', seed: int = 0, win_cov: float = 0.85, count: int = 6):
        pick = self.p3d.pick_indices(res['max_cov'], count = count)
        self.p3d.render_pusht3d_showcase(init_states, res, pick, title or out_prefix.name, *video_paths(out_prefix), action_scale = self.action_scale, seed = seed, win_cov = win_cov)

    def render_side_by_side(self, init_states: np.ndarray, method_results: list[tuple[str, dict]], task_indices: list[int], title: str, out_prefix: Path, *, seed: int = 0, win_cov: float = 0.85):
        self.p3d.render_pusht3d_side_by_side(init_states, method_results, task_indices, title, *video_paths(out_prefix), action_scale = self.action_scale, seed = seed, win_cov = win_cov)

    def render_explore_showcase(self, seeds: list[int], act_seq: np.ndarray, pot_steps: int, title: str, out_prefix: Path):
        self.p3d.render_pusht3d_explore_showcase(seeds, act_seq, pot_steps, title, *video_paths(out_prefix), action_scale = self.action_scale)

def make_backend(env_name: str, *, x_jepa_dir: str = '../x-jepa', num_workers: int = 8, envs_per_worker: int = 2, action_scale: tuple[float, float, float] = (0.45, 0.45, 0.05), start_mode: str = 'docking') -> BasePushTBackend:
    if env_name == 'pusht2d':
        return PushT2DEnvBackend(x_jepa_dir = x_jepa_dir)
    if env_name == 'pusht3d':
        return PushT3DEnvBackend(num_workers = num_workers, envs_per_worker = envs_per_worker, action_scale = action_scale, start_mode = start_mode)
    raise ValueError(f'Unknown env {env_name!r}; expected pusht2d or pusht3d')

# unsupervised sea state compressor

class SpectralClip(Module):
    def __init__(self, weight: Tensor, max_norm: float = 0.8, n_iters: int = 2):
        super().__init__()
        self.max_norm, self.n_iters = float(max_norm), n_iters
        mat = rearrange(weight, 'o ... -> o (...)')
        self.register_buffer('_u', l2norm(torch.randn(mat.shape[0], **dd(weight)), dim = 0))
        self.register_buffer('_v', l2norm(torch.randn(mat.shape[1], **dd(weight)), dim = 0))

    def forward(self, weight: Tensor) -> Tensor:
        mat = rearrange(weight, 'o ... -> o (...)')
        if self.training:
            with torch.no_grad():
                u, v = self._u, self._v
                for _ in range(self.n_iters):
                    v = l2norm(mat.T @ u, dim = 0)
                    u = l2norm(mat @ v, dim = 0)
                self._u.copy_(u)
                self._v.copy_(v)
        sigma = (self._u.clone() @ (mat @ self._v.clone())).abs()
        return weight / sigma.clamp(min = self.max_norm) * self.max_norm

class ReZeroMLP(Module):
    def __init__(self, dim_in: int, dim_hidden: int, dim_out: int, *, depth: int = 2, max_spectral_norm: float | None = None, orthogonal_skip_gain: float | None = None):
        super().__init__()

        def linear(di: int, do: int, bias: bool = True, gain: float | None = None) -> Linear:
            layer = Linear(di, do, bias = bias)
            if exists(gain):
                init.orthogonal_(layer.weight, gain = gain)
            if exists(max_spectral_norm):
                nn.utils.parametrize.register_parametrization(layer, 'weight', SpectralClip(layer.weight, max_spectral_norm))
            return layer

        self.skip = linear(dim_in, dim_out, bias = False, gain = orthogonal_skip_gain)
        layers, dim = [], dim_in
        for _ in range(depth):
            layers.extend((linear(dim, dim_hidden), SiLU()))
            dim = dim_hidden
        self.mlp = Sequential(*layers, linear(dim, dim_out))
        self.alpha = nn.Parameter(torch.zeros(()))

    def forward(self, x: Tensor) -> Tensor:
        return self.skip(x) + self.alpha * self.mlp(x)

class AffineProject(Module):
    def __init__(self, mean: Tensor, proj: Tensor):
        super().__init__()
        self.register_buffer('mean', mean.clone())
        self.register_buffer('proj', proj.clone())

    def forward(self, h: Tensor) -> Tensor:
        return F.linear(h - self.mean, self.proj)

class GeneralStateEncoder(Module):
    def __init__(self, mean: Tensor, std: Tensor, dim_in: int, dim_latent: int = 8, dim_hidden: int = 128):
        super().__init__()
        self.register_buffer('mean', mean.clone())
        self.register_buffer('std', std.clamp(min = 1e-4).clone())
        self.head = ReZeroMLP(dim_in, dim_hidden, dim_latent, depth = 2, max_spectral_norm = 0.8)

    def forward(self, x: Tensor) -> Tensor:
        return self.head((x - self.mean) / self.std)

class StateBridge(Module):
    def __init__(self, comp: StateCompressor, state_dim: int, dim_eff: int):
        super().__init__()
        comp.requires_grad_(False).eval()
        self.comp, self.state_dim, self.dim_eff, self.dim_policy_state = comp, state_dim, dim_eff, state_dim + dim_eff

    def train(self, mode: bool = True):
        super().train(mode)
        self.comp.eval()
        return self

    def slow_latent(self, state: Tensor) -> Tensor:
        return self.comp.encode(state)

    def policy_state(self, state: Tensor) -> Tensor:
        return cat((state, self.comp.encode(state)), dim = -1)

def make_compressor(mean: Tensor, std: Tensor, state_dim: int, action_dim: int, dim_latent: int = 8) -> StateCompressor:
    return StateCompressor(
        GeneralStateEncoder(mean, std, state_dim, dim_latent),
        dim_latent = dim_latent, dim_action = action_dim, obs_ndim = 1, regularizer = 'epiplexity',
        dynamics_loss_weight = 1., rollout_discount = 0.8, reg_weight = 0.10, l2norm_latent = False, eta = 20., mlp_reservoir_layers = 2
    )

def fit_state_compressor(backend: BasePushTBackend, device: torch.device, *, skill_len: int = 50, dim_latent: int = 8, warmup_eps: int = 256, steps: int = 1200, seed: int = 42):
    t0, horizon, spec = time.perf_counter(), 4, backend.spec
    lag_min, lag_max = backend.comp_lag_range(skill_len)
    rollout_len = backend.comp_rollout_len(skill_len)

    warm_obs, warm_act = backend.collect_random_rollouts(warmup_eps, rollout_len, device = device, seed = seed)
    flat = rearrange(warm_obs, 'b t d -> (b t) d')

    comp = make_compressor(flat.mean(dim = 0), flat.std(dim = 0), spec.state_dim, spec.action_dim, dim_latent).to(device)
    opt = AdamW(trainable_parameters(comp), lr = 3e-3, weight_decay = 1e-4)
    sch = CosineAnnealingLR(opt, T_max = max(1, steps), eta_min = 1e-5)

    weights = comp.rollout_discount ** arange(horizon, device = device)
    max_ts = rollout_len - max(horizon, lag_max)

    for _ in range(steps):
        ep = torch.randint(0, warm_obs.shape[0], (256,))
        ts = torch.randint(0, max_ts + 1, (256,))
        lags = torch.randint(lag_min, lag_max + 1, (256,))

        ep_idx, ts_idx = rearrange(ep, 'b -> b 1'), rearrange(ts, 'b -> b 1')
        h_seq = comp.encode(warm_obs[ep_idx, ts_idx + arange(horizon + 1)].to(device))
        h_lag = comp.encode(warm_obs[ep, ts + lags].to(device))

        pred_err = einx.mean('b h [d]', (comp.rollout(h_seq[:, 0], warm_act[ep_idx, ts_idx + arange(horizon)].to(device)) - h_seq[:, 1:]).square())
        pred_loss = (pred_err * weights).sum(dim = -1).mean() / weights.sum()
        slow_loss = (h_lag - h_seq[:, 0]).square().sum(dim = -1).mean()
        energy_loss = 0.5 * (h_seq[:, 0].square().sum(dim = -1).mean() + h_lag.square().sum(dim = -1).mean())
        step_opt(opt, pred_loss - 0.10 * comp.regularizer(h_seq[:, 0], h_lag) + 20. * slow_loss + 0.20 * energy_loss, trainable_parameters(comp), clip = None, sch = sch)

    comp.eval()
    sample_idx = torch.randperm(flat.shape[0])[:1500]
    latents = comp.encode_detached(flat[sample_idx].to(device)).cpu()
    mean = latents.mean(dim = 0)
    _, sv, vh = torch.linalg.svd(latents - mean, full_matrices = False)
    sv = sv / math.sqrt(latents.shape[0])

    dim_eff = max(2, min(dim_latent, int((sv >= 0.25 * sv[0]).sum().item())))
    comp.encoder[1] = AffineProject(mean, einx.multiply('k, k d -> k d', 0.40 / sv[:dim_eff].clamp(min = 1e-4), vh[:dim_eff])).to(device)

    whitened = comp.encode_detached(flat[sample_idx].to(device)).cpu()
    r2_xy = ridge_r2(whitened, flat[sample_idx, spec.blk_xy_slice])
    r2_rot = ridge_r2(whitened, flat[sample_idx, spec.blk_rot_slice])
    r2_ag = ridge_r2(whitened, flat[sample_idx, spec.agent_xy_slice])
    print(f'=== StateCompressor ({spec.name}, d_lat={dim_latent} -> k={dim_eff}, sv={[round(x, 2) for x in sv.tolist()]}, R2 blk_xy={r2_xy:.3f} rot={r2_rot:.3f} ag={r2_ag:.3f}, {time.perf_counter() - t0:.1f}s) ===', flush = True)
    return comp, dim_eff, warm_obs, warm_act

# world model, actors, critics & sparse value nets

def make_world_model(state_dim: int, action_dim: int, *, num_members: int = 3, dim_hidden: int = 256, depth: int = 3) -> Module:
    create = lambda: WorldModel(
        dim_state = state_dim, dim_action = action_dim, dim_sim_context = 0, dim_hiddens = (dim_hidden,) * depth,
        activation = SiLU(), normed_mlp = True, pred_residual_state = True, pred_terminal = False, pred_reward = False,
        num_contacts = 1, contact_loss_weight = 0.1, rollout_loss_decay = 0.95, state_noise_scale = 0.01, state_normalizer = True
    )
    return WorldModelEnsemble(create, num_members = num_members, rollout_mode = 'mean', bootstrap_resample = True) if num_members > 1 else create()

def skill_features(obs: Tensor, cond: Tensor, dim_eff: int, dim_skill: int) -> Tensor:
    h0, skill = cond.split((dim_eff, dim_skill), dim = -1)
    if obs.ndim == 3 and h0.ndim == 2:
        h0 = repeat(h0, 'b d -> b t d', t = obs.shape[1])
        skill = repeat(skill, 'b d -> b t d', t = obs.shape[1])
    return cat((obs, h0, obs[..., -dim_eff:] - h0, skill), dim = -1)

class BetaActor(Module):
    def __init__(self, dim_in: int, action_dim: int, *, dim_hidden: int = 128, depth: int = 2, dim_eff: int = 0, dim_skill: int = 0, init_conc: float = 8.):
        super().__init__()
        self.dim_eff, self.dim_skill = dim_eff, dim_skill
        self.net = NormedMLP(dim_in, *([dim_hidden] * depth), action_dim * 2, activation = SiLU())
        init.orthogonal_(self.net.layers[-1][0].weight, gain = 0.01)
        init.zeros_(self.net.layers[-1][0].bias)
        self.beta = MeanConcBeta(bounds = (-1., 1.), pos_fn = 'exp', init_conc = init_conc, clamp_exp = (-1.8, 4.), detach_entropy_mean = True)

    def params(self, x: Tensor | tuple[Tensor, ...], cond: Tensor | None = None) -> Tensor:
        obs, cond = (x[0], x[1] if len(x) == 2 else None) if isinstance(x, (list, tuple)) else (x, cond)
        feat = skill_features(obs, cond, self.dim_eff, self.dim_skill) if self.dim_skill > 0 else obs
        return rearrange(self.net(feat), '... (d p) -> ... d p', p = 2)

    def entropy(self, obs: Tensor, cond: Tensor | None = None) -> Tensor: return self.beta.entropy(self.params(obs, cond))
    def mean_action(self, obs: Tensor, cond: Tensor | None = None) -> Tensor: return self.beta.mean(self.params(obs, cond))

    def forward(self, x: Tensor | tuple[Tensor, ...]) -> Tensor:
        p = self.params(x)
        return self.beta.rsample(p) if self.training else self.beta.mean(p)

    @torch.no_grad()
    def act(self, obs: Tensor, cond: Tensor | None = None, *, deterministic: bool = False) -> Tensor:
        p = self.params(obs, cond)
        return self.beta.mean(p) if deterministic else self.beta.rsample(p)

class TwinCritic(Module):
    def __init__(self, dim_in: int, *, dim_hidden: int = 128, depth: int = 2, bridge: StateBridge | None = None, dim_skill: int = 0):
        super().__init__()
        self.bridge, self.dim_skill = bridge, dim_skill
        self.dim_eff = bridge.dim_eff if exists(bridge) else 0
        self.critics = ModuleList([
            Critic(dim_state = dim_in, dim_goal = 0, dim_sim_context = 0, dim_hiddens = (dim_hidden,) * depth, activation = SiLU(), normed_mlp = True, state_normalizer = False)
            for _ in range(2)
        ])

    def eval_from_states(self, state: Tensor, anchor_state: Tensor, skill: Tensor) -> Tensor:
        return self(state, goal = cat((self.bridge.slow_latent(anchor_state), skill), dim = -1))

    def forward(self, state: Tensor, goal = None, sim_context = None, returns: Tensor | None = None, mask: Tensor | None = None, **_) -> Tensor:
        obs = self.bridge.policy_state(state) if exists(self.bridge) else state
        feat = skill_features(obs, goal, self.dim_eff, self.dim_skill) if self.dim_skill > 0 else obs
        if exists(returns):
            return 0.5 * sum(c(feat, returns = returns, mask = mask) for c in self.critics)
        return torch.minimum(self.critics[0](feat), self.critics[1](feat))

class BinaryWinNet(Module):
    def __init__(self, dim_state: int, *, dim_hidden: int = 192, depth: int = 2, init_bias: float = -4.):
        super().__init__()
        self.nets = ModuleList([NormedMLP(dim_state, *([dim_hidden] * depth), 1, activation = SiLU()) for _ in range(2)])
        for net in self.nets:
            init.orthogonal_(net.layers[-1][0].weight, gain = 0.01)
            init.constant_(net.layers[-1][0].bias, init_bias)

    def bce_loss(self, states: Tensor, labels: Tensor) -> Tensor:
        return 0.5 * sum(F.binary_cross_entropy_with_logits(rearrange(net(states), '... 1 -> ...'), labels) for net in self.nets)

    def prob(self, states: Tensor) -> Tensor:
        p1, p2 = (torch.sigmoid(rearrange(net(states), '... 1 -> ...')) for net in self.nets)
        return torch.minimum(p1, p2)

class ContrastiveValueNet(Module):
    def __init__(self, dim_state: int, dim_goal: int, *, dim_hidden: int = 256, dim_embed: int = 64):
        super().__init__()
        self.phi = NormedMLP(dim_state, dim_hidden, dim_hidden, dim_embed, activation = SiLU())
        self.psi = NormedMLP(dim_goal, dim_hidden, dim_hidden, dim_embed, activation = SiLU())

    def value_from_zg(self, states: Tensor, win_zg: Tensor) -> Tensor:
        z_state, ps = pack([self.phi(states)], '* d')
        val = torch.logsumexp(-torch.cdist(z_state, win_zg), dim = -1) - math.log(max(1, win_zg.shape[0]))
        return unpack(val, ps, '*')[0]

def load_sea_checkpoint(sea_ckpt: str, device: torch.device, *, state_dim: int = 8, action_dim: int = 2) -> dict:
    ckpt = torch.load(sea_ckpt, map_location = 'cpu', weights_only = False)
    state_dim, action_dim = int(ckpt.get('state_dim', state_dim)), int(ckpt.get('action_dim', action_dim))
    dim_latent, dim_eff, dim_skill = int(ckpt['dim_latent']), int(ckpt['dim_eff']), int(ckpt['dim_skill'])
    dim_hidden, mlp_depth, num_wm = int(ckpt.get('dim_hidden', 128)), int(ckpt.get('mlp_depth', 2)), int(ckpt.get('num_wm_members', 3))

    comp = make_compressor(torch.zeros(state_dim), torch.ones(state_dim), state_dim, action_dim, dim_latent)
    comp.encoder[1] = AffineProject(torch.zeros(dim_latent), torch.eye(dim_eff, dim_latent))
    comp.load_state_dict(ckpt['comp'])

    bridge = StateBridge(comp.requires_grad_(False).eval().to(device), state_dim, dim_eff).to(device)
    world_model = make_world_model(state_dim, action_dim, num_members = num_wm, dim_hidden = int(ckpt.get('wm_dim_hidden', 256)), depth = int(ckpt.get('wm_depth', 3))).to(device)
    world_model.load_state_dict(ckpt['world_model'])

    dim_skill_in = bridge.dim_policy_state + 2 * dim_eff + dim_skill
    pot_actor = BetaActor(bridge.dim_policy_state, action_dim, dim_hidden = dim_hidden, depth = mlp_depth).to(device)
    skill_actor = BetaActor(dim_skill_in, action_dim, dim_hidden = dim_hidden, depth = mlp_depth, dim_eff = dim_eff, dim_skill = dim_skill).to(device)
    pot_critic = TwinCritic(bridge.dim_policy_state, dim_hidden = dim_hidden, depth = mlp_depth, bridge = bridge).to(device)

    for module, key in ((pot_actor, 'pot_actor'), (skill_actor, 'skill_actor'), (pot_critic, 'pot_critic')):
        module.load_state_dict(ckpt[key])
        module.requires_grad_(False).eval()

    return dict(comp = comp, bridge = bridge, world_model = world_model, pot_actor = pot_actor, skill_actor = skill_actor, pot_critic = pot_critic, dim_eff = dim_eff, dim_skill = dim_skill, num_wm_members = num_wm, state_dim = state_dim, action_dim = action_dim)

def load_stage2_world_model(use_emp: bool, sea_ckpt: str, no_emp_ckpt: str, backend: BasePushTBackend, device: torch.device):
    spec = backend.spec
    if use_emp:
        bundle = load_sea_checkpoint(sea_ckpt, device, state_dim = spec.state_dim, action_dim = spec.action_dim)
        assert (bundle['state_dim'], bundle['action_dim']) == (spec.state_dim, spec.action_dim)
        world_model, num_wm, comp, dim_goal, arm_label = bundle['world_model'], bundle['num_wm_members'], bundle['comp'], bundle['dim_eff'], 'With SEA Empowerment'
    else:
        ckpt = torch.load(no_emp_ckpt, map_location = 'cpu', weights_only = False) if Path(no_emp_ckpt).exists() else {}
        num_wm = int(ckpt.get('num_wm_members', 3))
        world_model = make_world_model(spec.state_dim, spec.action_dim, num_members = num_wm, dim_hidden = int(ckpt.get('wm_dim_hidden', spec.wm_hidden)), depth = int(ckpt.get('wm_depth', 3))).to(device)
        if 'world_model' in ckpt:
            world_model.load_state_dict(ckpt['world_model'])
        bundle, comp, dim_goal, arm_label = None, None, spec.state_dim, 'Without Empowerment'

    for module in world_model.modules():
        if hasattr(module, 'freeze') and hasattr(module, 'frozen') and getattr(module, '_initialized', False):
            module.freeze()
    return bundle, world_model, num_wm, comp, dim_goal, arm_label

# rollouts, policies & value-network guided cem

@torch.no_grad()
def rollout_policy_wm(world_model: Module, state: Tensor, policy_step: Callable, horizon: int) -> tuple[Tensor, Tensor, Tensor]:
    actions, states, uncs = [], [], []
    with temp_eval(world_model):
        for step in range(horizon):
            action = policy_step(step, state)
            out = world_model(state, action)
            state = out.state
            actions.append(action)
            states.append(state)
            uncs.append(default(getattr(out, 'epistemic_uncertainty', None), state.new_zeros(state.shape[0])))
    return stack(actions, dim = 1), stack(states, dim = 1), stack(uncs, dim = 1)

@torch.no_grad()
def rollout_wm(world_model: Module, state: Tensor, actions: Tensor) -> tuple[Tensor, Tensor]:
    _, states, uncs = rollout_policy_wm(world_model, state, lambda t, _s: actions[:, t], actions.shape[1])
    return states, uncs

@torch.no_grad()
def score_value_cem(states: Tensor, uncs: Tensor, *, win_net: BinaryWinNet, task_critic: Module, crl_net: ContrastiveValueNet, win_zg: Tensor, num_wins: int, win_feat_fn: Callable = lambda s: s, discount: float = 0.97, unc_weight: float = 0.08, pot_critic: Module | None = None) -> Tensor:
    batch, _, horizon, _ = states.shape
    w_td = min(1., num_wins / 16.)
    p_win = win_net.prob(win_feat_fn(states))
    end_states = rearrange(states[:, :, -1, :], 'b p d -> (b p) d')
    v_end = rearrange(task_critic(end_states), '(b p) -> b p', b = batch).clamp(0., 1.2)

    gammas = rearrange(discount ** arange(horizon, **dd(states)), 'h -> 1 1 h')
    g_task = (gammas * exclusive_cumprod(1. - p_win, dim = -1) * p_win).sum(dim = -1) + (discount ** horizon) * (1. - p_win).prod(dim = -1) * v_end

    v_crl = crl_net.value_from_zg(stack((states[:, :, horizon // 2, :], states[:, :, -1, :]), dim = 2), win_zg)
    score = (4. * w_td) * g_task + (1. - 0.72 * w_td) * 0.15 * (0.70 * v_crl[..., 1] + 0.30 * v_crl[..., 0]) - unc_weight * uncs.mean(dim = -1)

    w_emp = max(0., 0.70 * (1. - w_td))
    if exists(pot_critic) and w_emp > 0.:
        score = score + w_emp * 0.05 * rearrange(pot_critic(end_states), '(b p) -> b p', b = batch)
    return score

@dataclass
class ExplorePolicy:
    num_envs: int
    action_dim: int
    sea_bundle: dict | None
    device: torch.device
    pot_k: int = 8
    skill_k: int = 24
    rand_hold: int = 4
    scale_range: tuple[float, float] = (0.25, 1.)
    seed: int = 0

    def __post_init__(self):
        self.period = max(1, self.pot_k + self.skill_k)
        self.gen = torch.Generator(device = self.device).manual_seed(self.seed + 17)
        self.scale = torch.empty(self.num_envs, 1, device = self.device).uniform_(*self.scale_range, generator = self.gen)
        self.rand_act = torch.empty(self.num_envs, self.action_dim, device = self.device).uniform_(-1., 1., generator = self.gen)
        self.skill_z = l2norm(torch.randn(self.num_envs, self.sea_bundle['dim_skill'], device = self.device, generator = self.gen)) if exists(self.sea_bundle) else None
        self.anchor_h0 = None

    @torch.no_grad()
    def __call__(self, t: int, state: Tensor | None = None, _active = None, _obs = None) -> Tensor:
        if exists(self.sea_bundle):
            bridge, phase = self.sea_bundle['bridge'], t % self.period
            if phase < self.pot_k:
                return self.sea_bundle['pot_actor'].act(bridge.policy_state(state), deterministic = False)
            if phase == self.pot_k or not exists(self.anchor_h0):
                self.skill_z = l2norm(torch.randn(self.num_envs, self.sea_bundle['dim_skill'], device = self.device, generator = self.gen))
                self.anchor_h0 = bridge.slow_latent(state)
                self.scale.uniform_(*self.scale_range, generator = self.gen)
            return self.sea_bundle['skill_actor'].act(bridge.policy_state(state), cat((self.anchor_h0, self.skill_z), dim = -1), deterministic = False) * self.scale

        if t % self.rand_hold == 0:
            self.rand_act.uniform_(-1., 1., generator = self.gen)
        if t % self.period == 0:
            self.scale.uniform_(*self.scale_range, generator = self.gen)
        return self.rand_act * self.scale

def make_reactive_policy(task_actor: BetaActor, num_envs: int, *, deterministic: bool = True, det_frac: float = 0., device: torch.device) -> Callable:
    det_mask = arange(num_envs, device = device) < int(round(num_envs * det_frac))

    @torch.no_grad()
    def policy(_t: int, state: Tensor, _active = None, _obs = None) -> Tensor:
        with temp_eval(task_actor):
            if deterministic:
                return task_actor.act(state, deterministic = True)
            stoch = task_actor.act(state, deterministic = False)
            if not det_mask.any():
                return stoch
            return einx.where('b, b d, b d -> b d', det_mask, task_actor.act(state, deterministic = True), stoch)

    return policy

@dataclass
class ValueCEMPolicy:
    num_envs: int
    action_dim: int
    world_model: Module
    win_net: BinaryWinNet
    task_critic: Module
    crl_net: ContrastiveValueNet
    win_zg: Tensor
    num_wins: int
    task_actor: BetaActor | None
    sea_bundle: dict | None
    device: torch.device
    win_feat_fn: Callable = lambda s: s
    horizon: int = 10
    pop: int = 128
    gens: int = 3
    commit_k: int = 2
    action_noise: float = 0.
    explore_stuck: bool = False
    stag_thresh: float = 0.035
    rand_hold: int = 4
    discount: float = 0.97
    unc_weight: float = 0.08
    seed: int = 0
    warm_mean: Tensor | None = field(default = None, init = False)
    chosen: Tensor | None = field(default = None, init = False)

    def __post_init__(self):
        self.gen = torch.Generator(device = self.device).manual_seed(self.seed + 11)
        self.num_elites = max(2, int(self.pop * 0.10))
        self.pot_critic = self.sea_bundle['pot_critic'] if exists(self.sea_bundle) else None
        self.stuck_rem = torch.zeros(self.num_envs, dtype = torch.long, device = self.device)
        self.stuck_explore = ExplorePolicy(self.num_envs, self.action_dim, sea_bundle = self.sea_bundle, device = self.device, pot_k = 0, skill_k = 6, rand_hold = self.rand_hold, seed = self.seed + 31) if self.explore_stuck else None

    def _score(self, states: Tensor, uncs: Tensor) -> Tensor:
        return score_value_cem(states, uncs, win_net = self.win_net, task_critic = self.task_critic, crl_net = self.crl_net, win_zg = self.win_zg, num_wins = self.num_wins, win_feat_fn = self.win_feat_fn, discount = self.discount, unc_weight = self.unc_weight, pot_critic = self.pot_critic)

    def _score_one(self, states: Tensor, uncs: Tensor) -> Tensor:
        return self._score(rearrange(states, 'b h d -> b 1 h d'), rearrange(uncs, 'b h -> b 1 h'))[:, 0]

    def _plan(self, t: int, state: Tensor):
        with temp_eval(self.world_model), temp_eval(self.win_net), temp_eval(self.task_critic), temp_eval(self.crl_net):
            pi_acts, pi_score = None, None
            if exists(self.task_actor):
                with temp_eval(self.task_actor):
                    pi_acts, pi_s, pi_u = rollout_policy_wm(self.world_model, state, lambda _, s: self.task_actor.act(s, deterministic = True), self.horizon)
                pi_score = self._score_one(pi_s, pi_u)

            sea_acts = None
            num_sea = min(8, self.pop // 8) if (exists(self.sea_bundle) and self.num_wins < 32) else 0
            if num_sea > 0:
                sea_pol = ExplorePolicy(self.num_envs * num_sea, self.action_dim, sea_bundle = self.sea_bundle, device = self.device, pot_k = min(4, self.horizon // 2), skill_k = self.horizon, rand_hold = self.rand_hold, scale_range = (1., 1.), seed = self.seed + t)
                sea_raw, _, _ = rollout_policy_wm(self.world_model, repeat(state, 'b d -> (b k) d', k = num_sea), lambda step, s: sea_pol(step, s), self.horizon)
                sea_acts = rearrange(sea_raw, '(b k) h a -> b k h a', b = self.num_envs)

            init_mean = default(self.warm_mean, pi_acts)
            mean = init_mean.clone() if exists(init_mean) else torch.zeros((self.num_envs, self.horizon, self.action_dim), device = self.device)
            std = torch.full_like(mean, 0.70)
            state_rep = repeat(state, 'b d -> (b p) d', p = self.pop)

            for gen_idx in range(self.gens):
                noise = torch.randn((self.num_envs, self.pop, self.horizon, self.action_dim), device = self.device, generator = self.gen)
                acts = (rearrange(mean, 'b h a -> b 1 h a') + rearrange(std, 'b h a -> b 1 h a') * noise).clamp(-1., 1.)
                offset = 0
                if gen_idx == 0 and exists(pi_acts):
                    num_pi = self.pop // 4
                    pi_noise = torch.randn((self.num_envs, num_pi, self.horizon, self.action_dim), device = self.device, generator = self.gen) * 0.18
                    pi_noise[:, 0] = 0.
                    acts[:, :num_pi] = (rearrange(pi_acts, 'b h a -> b 1 h a') + pi_noise).clamp(-1., 1.)
                    offset = num_pi
                if gen_idx == 0 and exists(sea_acts):
                    acts[:, offset:offset + sea_acts.shape[1]] = sea_acts

                pred_s, pred_u = rollout_wm(self.world_model, state_rep, rearrange(acts, 'b p h a -> (b p) h a'))
                scores = self._score(rearrange(pred_s, '(b p) h d -> b p h d', b = self.num_envs), rearrange(pred_u, '(b p) h -> b p h', b = self.num_envs))
                elites = batched_index_select(acts, scores.topk(self.num_elites, dim = 1).indices, dim = 1)
                mean, std = elites.mean(dim = 1), elites.std(dim = 1).clamp(min = 0.05)

            chosen = mean
            if exists(pi_acts):
                chosen = einx.where('b, b h a, b h a -> b h a', pi_score > self._score_one(*rollout_wm(self.world_model, state, chosen)), pi_acts, chosen)
            self.chosen, self.warm_mean = chosen, CEMPlanner.shift_warm_start(chosen, commit_k = self.commit_k)

    @torch.no_grad()
    def __call__(self, t: int, state: Tensor, active: Tensor, obs_seq: Tensor) -> Tensor:
        step = t % self.commit_k
        if step == 0:
            self._plan(t, state)
        action = self.chosen[:, step]
        if self.action_noise > 0.:
            action = (action + self.action_noise * torch.randn((self.num_envs, self.action_dim), device = self.device, generator = self.gen)).clamp(-1., 1.)
        if exists(self.stuck_explore):
            if t >= 6:
                stagnated = active & (self.stuck_rem == 0) & ((state - obs_seq[:, t - 6].to(self.device)).norm(dim = -1) < self.stag_thresh)
                if stagnated.any():
                    self.stuck_rem[stagnated] = 6
            if (in_burst := active & (self.stuck_rem > 0)).any():
                action = einx.where('b, b d, b d -> b d', in_burst, self.stuck_explore(t, state), action)
                self.stuck_rem = (self.stuck_rem - in_burst.long()).clamp(min = 0)
        return action

@torch.no_grad()
def collect_switched_rollouts(backend: BasePushTBackend, num_envs: int, bridge: StateBridge, pot_actor: BetaActor, skill_actor: BetaActor, dim_skill: int, device: torch.device, *, skill_len: int = 50, max_switch_steps: int = 20, use_potential: bool = False):
    switch_t = einx.where('b, , b -> b', torch.rand(num_envs) < 0.30, 0, torch.randint(1, max_switch_steps + 1, (num_envs,))) if use_potential else torch.zeros(num_envs, dtype = torch.long)
    skills, h0_map = sample_skills(num_envs, dim_skill, device = device), {}

    def step_fn(t: int, state: Tensor, slc: slice) -> Tensor:
        key, state_dev = slc.start, state.to(device)
        pol_state, switch_chunk = bridge.policy_state(state_dev), switch_t[slc]
        if t == 0:
            h0_map[key] = bridge.slow_latent(state_dev)
        if (at_sw := switch_chunk == t).any():
            h0_map[key][at_sw.to(device)] = bridge.slow_latent(state_dev[at_sw.to(device)])
        skill_act = skill_actor.act(pol_state, cat((h0_map[key], skills[slc]), dim = -1), deterministic = False)
        in_pot = (t < switch_chunk).to(device)
        return einx.where('b, b d, b d -> b d', in_pot, pot_actor.act(pol_state, deterministic = False), skill_act) if in_pot.any() else skill_act

    with temp_eval(pot_actor), temp_eval(skill_actor):
        all_states, all_actions = backend.rollout_explore(num_envs, int(switch_t.max().item()) + skill_len, step_fn)

    row_idx, sw_col = rearrange(arange(num_envs), 'b -> b 1'), rearrange(switch_t, 'b -> b 1')
    return all_states[row_idx, sw_col + arange(skill_len + 1)], all_actions[row_idx, sw_col + arange(skill_len)], skills.cpu(), all_states, all_actions

# evaluation, plots & 2d rendering

@torch.no_grad()
def eval_wm_h10(backend: BasePushTBackend, world_model: Module, test_push: dict, device: torch.device) -> dict:
    spec = backend.spec
    pred = rollout_wm(world_model, test_push['obs'][:, 0].to(device), test_push['act'].to(device))[0].cpu()
    true, xy, rot = test_push['obs'][:, 1:], spec.blk_xy_slice, spec.blk_rot_slice
    th_p, th_t = torch.atan2(pred[:, 9, rot.start + 1], pred[:, 9, rot.start]), torch.atan2(true[:, 9, rot.start + 1], true[:, 9, rot.start])
    blk_err = round(float((pred[:, 9, xy] - true[:, 9, xy]).norm(dim = -1).mean() * spec.dist_scale), 2 if spec.dist_unit == 'cm' else 1)
    rot_err = round(float(torch.atan2((th_p - th_t).sin(), (th_p - th_t).cos()).abs().mean() * 180. / math.pi), 1)
    out = dict(h10_blk = blk_err, h10_rot_deg = rot_err)
    if spec.name == 'pusht2d':
        out['h10_blk_px'] = blk_err
    return out

def summarize_sparse(res: dict) -> dict:
    cov = res['max_cov']
    return dict(
        sr_pct = round(float(res['won'].float().mean() * 100.), 1),
        ge90_pct = round(float((cov >= 0.90).float().mean() * 100.), 1),
        win95_pct = round(float((cov > 0.95).float().mean() * 100.), 1),
        mean_cov = round(float(cov.mean()), 3),
        fin_dist = round(float(res['fin_dist'].mean()), 1)
    )

@torch.no_grad()
def evaluate_sea(backend: BasePushTBackend, bridge: StateBridge, clf: SkillClassifier, pot_actor: BetaActor, skill_actor: BetaActor, *, dim_skill: int, device: torch.device, pot_steps: int = 20, skill_len: int = 50, discount: float = 0.96, num_skills: int = 16, return_rollout: bool = False):
    spec = backend.spec
    gen = torch.Generator().manual_seed(12345)
    skills = l2norm(cat((torch.eye(dim_skill), -torch.eye(dim_skill), torch.randn(num_skills, dim_skill, generator = gen)))[:num_skills]).to(device)
    init_states, eval_seed = backend.eval_sea_init(num_skills)
    h0_map: dict[int, Tensor] = {}

    def step_fn(t: int, state: Tensor, slc: slice) -> Tensor:
        key, state_dev = slc.start, state.to(device)
        if t == pot_steps:
            h0_map[key] = bridge.slow_latent(state_dev)
        pol_state = bridge.policy_state(state_dev)
        return pot_actor.act(pol_state, deterministic = True) if t < pot_steps else skill_actor.act(pol_state, cat((h0_map[key], skills[slc]), dim = -1), deterministic = True)

    with temp_eval(clf), temp_eval(pot_actor), temp_eval(skill_actor):
        obs, act = backend.rollout_explore(num_skills, pot_steps + skill_len, step_fn, seed = eval_seed, reset_to_state = init_states)
        blk_xy, agent_xy = spec.blk_xy_slice, spec.agent_xy_slice
        disp = ((obs[:, -1, blk_xy] - obs[:, pot_steps, blk_xy]) * spec.dist_scale).norm(dim = -1)
        pot_d = ((obs[:, pot_steps, agent_xy] - obs[:, pot_steps, blk_xy]) * spec.dist_scale).norm(dim = -1)
        future_t = pot_steps + sample_truncated_geometric(torch.full((num_skills,), skill_len, dtype = torch.long), discount)
        mi = clf.reward(bridge.policy_state(obs[:, pot_steps].to(device)), bridge.policy_state(obs[arange(num_skills), future_t].to(device)), skills, partition_weight = 1., increment_step = False).mean().item()

    metrics = dict(touch = float((disp > spec.touch_disp_thresh).float().mean()), disp = float(disp.mean()), pot_d = float(pot_d.mean()), mi = float(mi))
    return (metrics, obs, act, disp, eval_seed) if return_rollout else metrics

def render_rollout_grid_2d(fp_mod, trajs: dict, indices: list[int], out_prefix: Path, *, cell: int = 188, fps: int = 12):
    cols = min(4, len(indices))
    rows, num_frames = max(1, len(indices) // cols), trajs['agent_pos'].shape[1]
    idx = indices[:rows * cols]
    frames = fp_mod.render(rearrange(trajs['agent_pos'][idx].cpu(), 'b t d -> (b t) d'), rearrange(trajs['block_pose'][idx].cpu(), 'b t d -> (b t) d'), cell, cell, antialias = 2)
    grid = rearrange(F.pad(frames, (0, 0, 2, 2, 2, 2), value = 24).numpy(), '(r c t) h w ch -> t (r h) (c w) ch', r = rows, c = cols, t = num_frames)

    stride = 2 if num_frames > 45 else 1
    seq = list(grid[::stride]) + ([grid[-1]] if (num_frames - 1) % stride else []) + [grid[-1]] * 8
    png, gif, mp4 = video_paths(out_prefix)
    imageio.imwrite(str(png), seq[-1])
    imageio.mimsave(str(gif), seq, fps = fps, loop = 0)
    imageio.mimsave(str(mp4), seq, fps = fps, codec = 'libx264', quality = 8)

def plot_sparse_curves(emp_rows: list[dict], out_png: Path, *, no_emp_rows: list[dict] | None = None, win_cov: float = 0.85, target_sr: float = 95., dist_unit: str = 'px', title_name: str = 'PushT'):
    h10_val = lambda r: float(r.get('h10_blk', r.get('h10_blk_px', 0.)))
    fig, axes = plt.subplots(2, 2, figsize = (13.5, 9.0), dpi = 150)
    ax_sr, ax_cov, ax_win, ax_wm = axes.flat

    arms = [(emp_rows, '-', '#2563eb', '#059669', 'With SEA Empowerment')]
    if exists(no_emp_rows):
        arms.append((no_emp_rows, '--', '#dc2626', '#9ca3af', 'Without Empowerment'))

    for rows, ls, color_cem, color_pi, label in arms:
        xs = [r['env_steps'] / 1000. for r in rows]
        ax_sr.plot(xs, [r['cem_sr_pct'] for r in rows], ls + 'D', color = color_cem, lw = 2.4, ms = 4.5, label = f'{label}: Value-Net CEM')
        ax_sr.plot(xs, [r['pi_sr_pct'] for r in rows], ls + 'o', color = color_pi, lw = 2.0, ms = 4.0, label = f'{label}: Reactive pi_task')
        ax_cov.plot(xs, [r['cem_mean_cov'] * 100. for r in rows], ls + 'D', color = color_cem, lw = 2.4, ms = 4.5, label = f'{label}: Value-Net CEM')
        ax_cov.plot(xs, [r['pi_mean_cov'] * 100. for r in rows], ls + 'o', color = color_pi, lw = 2.0, ms = 4.0, label = f'{label}: Reactive pi_task')
        ax_win.plot(xs, [r['total_wins'] for r in rows], ls + 's', color = color_cem, lw = 2.4, ms = 4.5, label = label)
        ax_wm.plot(xs, [h10_val(r) for r in rows], ls + 'o', color = color_cem, lw = 2.3, ms = 4.0, label = label)

    ax_sr.axhline(target_sr, color = '#16a34a', ls = ':', lw = 1.4, label = f'{target_sr:.0f}% Target')
    ax_cov.axhline(win_cov * 100., color = '#64748b', ls = ':', lw = 1.4, label = f'Win Threshold ({win_cov * 100:.0f}%)')

    max_err = max(5. if dist_unit == 'cm' else 50., max(h10_val(r) for rows, *_ in arms for r in rows) * 1.2)
    for ax, title, ylabel, ylim in [
        (ax_sr, f'Binary Sparse SR (cov >= {win_cov:.2f})', 'Success Rate (%)', (-2, 105)),
        (ax_cov, 'Mean Max Coverage (Passive Eval Metric)', 'Mean Max Coverage (%)', (0, 102)),
        (ax_win, 'Cumulative Binary Wins (r = 1)', 'Winning Episodes', None),
        (ax_wm, 'WM 10-Step Contact Error', f'Block Error ({dist_unit})', (0, max_err))
    ]:
        ax.set(title = title, ylabel = ylabel, xlabel = 'Task Environment Steps (k)')
        if exists(ylim):
            ax.set(ylim = ylim)
        ax.grid(True, alpha = 0.28)
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(fontsize = 8.)

    fig.suptitle(f'Pure Binary Sparse {title_name} (Zero Custom Geometry) — SuperMimic WM + Critic + Policy', fontsize = 12., fontweight = 'bold')
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)

# stage 1 - unsupervised sea empowerment with supermimic

def estimate_emp_seq(target_critic: TwinCritic, states: Tensor, dim_skill: int, discount: float) -> Tensor:
    emp = estimate_empowerment(rearrange(states, 'b t d -> (b t) d'), target_critic.eval_from_states, dim_skill, num_skills = 8, discount = discount, clamp_min = None)
    return rearrange(emp, '(b t) -> b t', b = states.shape[0])

@torch.no_grad()
def relabel_her(skill_buf: ReplayBuffer, clf: SkillClassifier, bridge: StateBridge, batch, skill_len: int, her_prob: float, device: torch.device) -> Tensor:
    if her_prob <= 0.:
        return batch.skill
    ep_idx, t_idx = batch.indices[:, 0].cpu(), batch.indices[:, 1].cpu()
    rem = skill_len - t_idx
    rand_fut = t_idx + (torch.rand(len(ep_idx)) * rem.float()).long().clamp(max = rem - 1)
    future_t = einx.where('b, , b -> b', torch.rand(len(ep_idx)) < 0.5, skill_len - 1, rand_fut)
    future_s = torch.from_numpy(skill_buf.data['next_state'][ep_idx.numpy(), future_t.numpy()].copy()).to(device)
    delta = clf.encode_state(bridge.policy_state(future_s)) - clf.encode_state(bridge.policy_state(batch.anchor))
    mask = (torch.rand(len(ep_idx), device = device) < her_prob) & (delta.norm(dim = -1) > clf.temperature)
    return einx.where('b, b d, b d -> b d', mask, l2norm(delta), batch.skill) if mask.any() else batch.skill

def imagined_sea_step(sm: SuperMimic, bridge: StateBridge, actor: BetaActor, actor_opt, actor_sch, critic: TwinCritic, critic_opt, start_states: Tensor, *, horizon: int, ent_weight: float, cond: Tensor | None = None, refs: dict | None = None):
    roll = sm(start_states, actor_cond = cond, references = refs, num_rollout_timesteps = horizon)
    ent = actor.entropy(bridge.policy_state(roll.states[:, :-1].detach()), cond).mean()
    loss = sm.actor_loss(roll.rewards, final_state = roll.states[:, -1], final_goal = cond, uncertainties = roll.uncertainties, actions = roll.actions) - ent_weight * ent
    step_opt(actor_opt, loss, actor.parameters(), sch = actor_sch)

    imag_rew = roll.rewards.detach() - (sm.epistemic_penalty_weight * roll.uncertainties.detach() if exists(roll.uncertainties) else 0.)
    update_critic(sm, critic, critic_opt, roll.states, imag_rew, goals = cond)

def train(
    pusht3d: bool = False, env: str = 'pusht2d', x_jepa_dir: str = '../x-jepa', out_dir: str = '', device: str = 'auto',
    rounds: int | None = None, num_envs: int | None = None, skill_len: int | None = None, max_switch_steps: int | None = None,
    comp_warmup_eps: int | None = None, comp_steps: int = 1200, warmup_wm_updates: int = 300, wm_updates: int = 16,
    policy_updates: int = 10, critic_updates: int = 14, pot_start_round: int = 12,
    dim_hidden: int | None = None, wm_dim_hidden: int | None = None, batch_size: int = 256, eval_every: int = 10,
    num_workers: int = 8, envs_per_worker: int = 2, action_scale: tuple[float, float, float] = (0.45, 0.45, 0.05),
    seed: int = 42, _backend = None
):
    """Stage 1: Unsupervised SEA empowerment using shared SuperMimic WorldModelEnsemble (2D or 3D PushT)."""
    env_name = resolve_env(env, pusht3d)
    out_dir = out_dir or default_run_paths(env_name)['stage1_sea']

    with open_run(env_name, out_dir, device, seed, backend = _backend, x_jepa_dir = x_jepa_dir, num_workers = num_workers, envs_per_worker = envs_per_worker, action_scale = action_scale) as (dev, backend, out_path):
        spec = backend.spec
        rounds = default(rounds, spec.rounds)
        num_envs = default(num_envs, spec.num_envs)
        skill_len = default(skill_len, spec.skill_len)
        max_switch_steps = default(max_switch_steps, spec.max_switch_steps)
        dim_hidden, wm_dim_hidden = default(dim_hidden, spec.stage1_hidden), default(wm_dim_hidden, spec.wm_hidden)
        state_dim, action_dim = spec.state_dim, spec.action_dim
        discount, pot_discount = 0.96, 0.95
        wm_h, imag_h, pot_imag_h, crit_h = min(10, skill_len), min(20, skill_len), min(16, skill_len), min(24, skill_len)

        # compressor, classifier & world model

        comp, dim_eff, warm_obs, warm_act = fit_state_compressor(backend, dev, skill_len = skill_len, warmup_eps = default(comp_warmup_eps, spec.comp_warmup_eps), steps = comp_steps, seed = seed)
        dim_skill = dim_eff
        bridge = StateBridge(comp, state_dim, dim_eff).to(dev)

        clf = SkillClassifier(
            ReZeroMLP(dim_eff, 64, dim_skill, depth = 1, orthogonal_skip_gain = 0.5),
            total_steps = rounds, anneal_fracs = (0.30, 0.75), temperature = 0.10, noise_std = 0.05,
            num_samples = 512, sigreg_weight = 0.03, sigreg_scale = 0.20, extract_obs = lambda s: s[..., -dim_eff:]
        ).to(dev)
        clf_opt = Adam(clf.parameters(), lr = 3e-4)

        world_model = make_world_model(state_dim, action_dim, dim_hidden = wm_dim_hidden).to(dev)
        wm_trainer = WorldModelTrainer(world_model, lr = 1e-3, weight_decay = 1e-3, max_grad_norm = 1., lr_end = 2.5e-4, total_steps = warmup_wm_updates + rounds * wm_updates)

        # skill & potential actors/critics

        dim_skill_in = bridge.dim_policy_state + 2 * dim_eff + dim_skill
        skill_actor = BetaActor(dim_skill_in, action_dim, dim_hidden = dim_hidden, dim_eff = dim_eff, dim_skill = dim_skill).to(dev)
        pot_actor = BetaActor(bridge.dim_policy_state, action_dim, dim_hidden = dim_hidden).to(dev)
        skill_critic = TwinCritic(dim_skill_in, dim_hidden = dim_hidden, bridge = bridge, dim_skill = dim_skill).to(dev)
        pot_critic = TwinCritic(bridge.dim_policy_state, dim_hidden = dim_hidden, bridge = bridge).to(dev)

        def skill_rew(next_s: Tensor, refs, **_) -> Tensor:
            with frozen(clf, eval = True):
                emb, horizon = clf.encode_state(bridge.policy_state(next_s)), next_s.shape[1]
                rew = effective_reward(repeat(refs['anchor_embed'], 'b d -> (b t) d', t = horizon), rearrange(emb, 'b t d -> (b t) d'), repeat(refs['skill'], 'b d -> (b t) d', t = horizon), temperature = clf.temperature, num_samples = 256, partition_weight = clf.partition_weight)
                return rearrange(rew, '(b t) -> b t', t = horizon)

        def pot_rew(next_s: Tensor, _refs, **_) -> Tensor:
            with frozen(skill_sm.target_critic, eval = True):
                return estimate_emp_seq(skill_sm.target_critic, next_s, dim_skill, discount)

        to_pol = lambda s, _: bridge.policy_state(s)
        skill_sm = make_supermimic(skill_actor, world_model, skill_critic, dev, state_to_obs = to_pol, reward_fn = skill_rew, discount_factor = discount, epistemic_penalty_weight = 0.5)
        pot_sm = make_supermimic(pot_actor, world_model, pot_critic, dev, state_to_obs = to_pol, reward_fn = pot_rew, discount_factor = pot_discount, epistemic_penalty_weight = 0.25)

        skill_actor_opt = AdamW(skill_actor.parameters(), lr = 7e-4, betas = (0.9, 0.95), weight_decay = 1e-5)
        pot_actor_opt = AdamW(pot_actor.parameters(), lr = 7e-4, betas = (0.9, 0.95), weight_decay = 1e-5)
        skill_actor_sch = CosineAnnealingLR(skill_actor_opt, T_max = max(1, rounds * policy_updates), eta_min = 1e-4)
        pot_actor_sch = CosineAnnealingLR(pot_actor_opt, T_max = max(1, max(1, rounds - pot_start_round + 1) * 4), eta_min = 1e-4)
        skill_critic_opt = AdamW(trainable_parameters(skill_critic), lr = 1e-3, weight_decay = 1e-5)
        pot_critic_opt = AdamW(trainable_parameters(pot_critic), lr = 1e-3, weight_decay = 1e-5)

        # replay buffers & warmup

        fields, max_pot_t = wm_fields(state_dim, action_dim), max(warm_act.shape[1], max_switch_steps + skill_len)
        skill_buf = make_buffer(out_path / 'replay_skill', 4096, skill_len, fields, dict(anchor = ('float', state_dim), skill = ('float', dim_skill)))
        pot_buf = make_buffer(out_path / 'replay_pot', 2800, max_pot_t, fields)

        slow_deltas = lambda s: (lambda h: (h[:, 1:] - h[:, :-1]).norm(dim = -1))(comp.encode_detached(s.to(dev)).cpu())
        warm_dh = slow_deltas(warm_obs)
        dh_thresh = max(0.012, min(0.04, max(3.5 * float(warm_dh.median()), 0.7 * float(torch.quantile(rearrange(warm_dh, 'b t -> (b t)'), 0.94)))))
        print(f'  dh_thresh={dh_thresh:.4f} (warm contact_pct={(warm_dh > dh_thresh).float().mean().item() * 100:.2f}%)', flush = True)

        moved_fields = lambda dh: dict(contacts = rearrange((dh > dh_thresh).float(), 'b t -> b t 1'), has_moved = dh > dh_thresh)
        store_episodes(pot_buf, warm_obs, warm_act, step_fields = moved_fields(warm_dh))

        def collect_round(use_pot: bool, sw_steps: int = max_switch_steps) -> int:
            sk_s, sk_a, z, all_s, all_a = collect_switched_rollouts(backend, num_envs, bridge, pot_actor, skill_actor, dim_skill, dev, skill_len = skill_len, max_switch_steps = sw_steps, use_potential = use_pot)
            store_episodes(skill_buf, sk_s, sk_a, step_fields = moved_fields(slow_deltas(sk_s)), meta = dict(anchor = sk_s[:, 0], skill = z))
            store_episodes(pot_buf, all_s, all_a, step_fields = moved_fields(slow_deltas(all_s)))
            return all_a.shape[0] * all_a.shape[1]

        for _ in range(4):
            collect_round(use_pot = False, sw_steps = 0)

        recent = 384 * max_pot_t
        wm_mix = [(0.40, dict(filter_fields = dict(has_moved = True), window_filter_mode = 'any')), (0.35, dict(max_age = recent)), (0.25, dict())]
        sk_mix = [(0.65, dict(max_age = 384 * skill_len)), (0.35, dict())]
        pot_mix = [(0.60, dict(max_age = recent)), (0.40, dict())]
        fresh_mix = [(0.50, dict(filter_fields = dict(has_moved = True))), (0.50, dict(max_age = recent))]
        fit_wm(wm_trainer, pot_buf, warmup_wm_updates, batch_size = batch_size, horizon = wm_h, mixture = wm_mix, device = dev)

        # training loop

        start_time, env_steps, history = time.perf_counter(), 0, []
        test_push = backend.build_heldout_push_tasks(seed = 999)

        for rnd in range(1, rounds + 1):
            env_steps += collect_round(use_pot = rnd > pot_start_round)
            clf.set_step_(rnd)
            fit_wm(wm_trainer, pot_buf, wm_updates, batch_size = batch_size, horizon = wm_h, mixture = wm_mix, device = dev)

            clf.train()
            for _ in range(10):
                b = sample_buf(skill_buf, batch_size, dev, horizon = skill_len, max_age = 512 * skill_len, replacement = min(skill_buf.num_episodes, 512) < batch_size, fields = ('next_state',), to_named_tuple = ('anchor', 'next_state', 'skill'))
                ft = sample_truncated_geometric(torch.full((batch_size,), skill_len, dtype = torch.long, device = dev), discount) - 1
                step_opt(clf_opt, clf(bridge.policy_state(b.anchor), bridge.policy_state(b.next_state[arange(batch_size, device = dev), ft]), b.skill), clf.parameters(), clip = 10.)

            progress = (rnd - 1) / max(1, rounds - 1)
            her_prob = 0.50 * (1. - progress)
            ent_coef = 0.0025 + 0.0095 * 0.5 * (1. + math.cos(math.pi * progress))

            skill_critic.train()
            for _ in range(critic_updates):
                b = sample_buf(skill_buf, batch_size, dev, horizon = crit_h, mixture = sk_mix, fields = ('state', 'next_state'), return_indices = True)
                z = relabel_her(skill_buf, clf, bridge, b, skill_len, her_prob, dev)
                with torch.no_grad():
                    rews = clf.reward(repeat(bridge.policy_state(b.anchor), 'b d -> b t d', t = crit_h), bridge.policy_state(b.next_state), repeat(z, 'b d -> b t d', t = crit_h), increment_step = False)
                    goals = cat((bridge.slow_latent(b.anchor), z), dim = -1)
                update_critic(skill_sm, skill_critic, skill_critic_opt, cat((b.state, b.next_state[:, -1:]), dim = 1), rews, goals = goals)

            skill_actor.train()
            for _ in range(policy_updates):
                mb = sample_buf(skill_buf, batch_size // 2, dev, timestep_level = True, mixture = sk_mix, fields = ('state',), return_indices = True)
                fb = sample_buf(pot_buf, batch_size - batch_size // 2, dev, timestep_level = True, mixture = fresh_mix, fields = ('state',))
                s_in, s_anc = cat((mb.state, fb.state)), cat((mb.anchor, fb.state))
                z = cat((relabel_her(skill_buf, clf, bridge, mb, skill_len, her_prob, dev), sample_skills(fb.state.shape[0], dim_skill, device = dev)))
                with torch.no_grad(), temp_eval(clf):
                    cond, anc_emb = cat((bridge.slow_latent(s_anc), z), dim = -1), clf.encode_state(bridge.policy_state(s_anc))
                imagined_sea_step(skill_sm, bridge, skill_actor, skill_actor_opt, skill_actor_sch, skill_critic, skill_critic_opt, s_in, horizon = imag_h, ent_weight = ent_coef, cond = cond, refs = dict(anchor_embed = anc_emb, skill = z))

            if rnd >= pot_start_round:
                pot_critic.train()
                for _ in range(8):
                    pb = sample_buf(pot_buf, batch_size, dev, horizon = crit_h, mixture = pot_mix, fields = ('state', 'next_state'))
                    with torch.no_grad(), temp_eval(skill_sm.target_critic):
                        emp = estimate_emp_seq(skill_sm.target_critic, pb.next_state, dim_skill, discount)
                    update_critic(pot_sm, pot_critic, pot_critic_opt, cat((pb.state, pb.next_state[:, -1:]), dim = 1), emp)

                pot_actor.train()
                for _ in range(4):
                    s0 = sample_buf(pot_buf, batch_size, dev, timestep_level = True, mixture = pot_mix, fields = ('state',)).state
                    imagined_sea_step(pot_sm, bridge, pot_actor, pot_actor_opt, pot_actor_sch, pot_critic, pot_critic_opt, s0, horizon = pot_imag_h, ent_weight = 0.004)

            if rnd == 1 or rnd % eval_every == 0 or rnd == rounds:
                ev = evaluate_sea(backend, bridge, clf, pot_actor, skill_actor, dim_skill = dim_skill, device = dev, pot_steps = max_switch_steps, skill_len = skill_len, discount = discount)
                h10 = eval_wm_h10(backend, world_model, test_push, dev)
                history.append(dict(round = rnd, env_steps = env_steps, **h10, **ev))
                u = spec.dist_unit
                print(f'rnd={rnd:3d} | steps={env_steps:7d} | H10={h10["h10_blk"]:4.2f}{u} ({h10["h10_rot_deg"]:4.1f}deg) | pot_d={ev["pot_d"]:4.1f}{u} | tch={ev["touch"]*100:5.1f}% | disp={ev["disp"]:5.1f}{u} | MI={ev["mi"]:.2f} | {time.perf_counter() - start_time:5.0f}s', flush = True)

        if spec.name == 'pusht3d':
            _, _, ev_act, ev_disp, ev_seed = evaluate_sea(backend, bridge, clf, pot_actor, skill_actor, dim_skill = dim_skill, device = dev, pot_steps = max_switch_steps, skill_len = skill_len, discount = discount, return_rollout = True)
            pick = [int(i) for i in np.argsort(-ev_disp.numpy())[:6]]
            backend.render_explore_showcase([int(ev_seed) + i for i in pick], ev_act[pick].numpy(), max_switch_steps, 'PushT3D Stage-1 SEA Skills (Zero Task Rewards)', out_path / 'explore_skills')

        torch.save(dict(
            env = spec.name, state_dim = state_dim, action_dim = action_dim, input_mode = 'state',
            dim_latent = 8, dim_eff = dim_eff, dim_skill = dim_skill, num_wm_members = 3, wm_dim_hidden = wm_dim_hidden,
            wm_depth = 3, dim_hidden = dim_hidden, mlp_depth = 2, comp = comp.state_dict(), classifier = clf.state_dict(),
            world_model = world_model.state_dict(), skill_actor = skill_actor.state_dict(), skill_critic = skill_critic.state_dict(),
            pot_actor = pot_actor.state_dict(), pot_critic = pot_critic.state_dict(), history = history
        ), out_path / 'checkpoint.pt')
        print(f'Saved Stage-1 SEA checkpoint to {out_path / "checkpoint.pt"} ({env_steps:,} steps in {time.perf_counter() - start_time:.1f}s)', flush = True)
        return history

# stage 2 - without-empowerment baseline & binary-sparse solver

class SparseMemory:
    """Ring buffer for Contrastive RL pairs plus discovered binary-win episode/state pools."""

    def __init__(self, cap: int, max_len: int, state_dim: int, dim_goal: int, goal_feat_fn: Callable[[Tensor], Tensor], device: torch.device):
        self.cap, self.max_len, self.state_dim, self.goal_feat, self.device = cap, max_len, state_dim, goal_feat_fn, device
        self.states = torch.zeros(cap, max_len + 1, state_dim, device = device)
        self.goals = torch.zeros(cap, max_len + 1, dim_goal, device = device)
        self.lengths = torch.zeros(cap, dtype = torch.long, device = device)
        self.ptr = self.size = self.total_wins = 0
        self.win_eps, self.win_states, self.hard_negs = deque(maxlen = 1500), deque(maxlen = 1500), deque(maxlen = 1500)

    def ingest(self, res: dict, task_buf: ReplayBuffer, ret_buf: ReplayBuffer, *, to_ret: bool = False):
        obs, act, rew, done, lengths, won = (res[k] for k in ('obs_seq', 'act_seq', 'rew_seq', 'done_seq', 'lengths', 'won'))
        with torch.no_grad():
            g_all = self.goal_feat(obs.to(self.device))

        ret_added = 0
        for i in range(len(obs)):
            ep_len = int(lengths[i])
            if ep_len < 2:
                continue

            is_win = bool(won[i])
            ep_obs, ep_act, ep_rew, ep_done, ep_goal = obs[i, :ep_len + 1], act[i, :ep_len], rew[i, :ep_len], done[i, :ep_len], g_all[i, :ep_len + 1]
            moved = (ep_goal[1:] - ep_goal[:-1]).norm(dim = -1).cpu() > 0.02

            for _ in range((2 if is_win else 1) if ep_len >= 4 else 0):
                capped = min(ep_len, self.max_len)
                self.states[self.ptr, :capped + 1], self.goals[self.ptr, :capped + 1], self.lengths[self.ptr] = ep_obs[:capped + 1].to(self.device), ep_goal[:capped + 1], capped
                self.ptr = (self.ptr + 1) % self.cap
                self.size = min(self.cap, self.size + 1)

            obs_b, act_b = rearrange(ep_obs, 't d -> 1 t d'), rearrange(ep_act, 't d -> 1 t d')
            step_fields = dict(reward = rearrange(ep_rew, 't -> 1 t'), done = rearrange(ep_done, 't -> 1 t'), contacts = rearrange(moved.float(), 't -> 1 t 1'), has_moved = rearrange(moved, 't -> 1 t'))
            store_episodes(task_buf, obs_b, act_b, step_fields = step_fields)
            if to_ret and not is_win and ret_buf.num_episodes < 512 and ret_added < 64:
                ret_added += 1
                store_episodes(ret_buf, obs_b, act_b, step_fields = step_fields)

            if is_win:
                self.total_wins += 1
                self.win_eps.append((ep_obs.clone(), ep_act.clone(), ep_rew.clone(), ep_done.clone()))
                self.win_states.append(ep_obs[-1].clone())
                self.hard_negs.append(ep_obs[max(0, ep_len - 12):ep_len].clone())

    def sample_crl_pairs(self, batch_size: int = 512) -> tuple[Tensor, Tensor]:
        cand = batch_size * 3
        ep = torch.randint(0, self.size, (cand,), device = self.device)
        ep_lens = self.lengths[ep]
        ts = (torch.rand(cand, device = self.device) * (ep_lens - 2).clamp(min = 1).float()).long()
        rem = (ep_lens - ts).clamp(min = 1)
        dt = torch.where(torch.rand(cand, device = self.device) < 0.35, torch.randint(1, 7, (cand,), device = self.device).clamp(max = rem), sample_truncated_geometric(rem, 0.95))

        s_cur, g_fut = self.states[ep, ts], self.goals[ep, ts + dt]
        dg = (g_fut - self.goals[ep, ts]).norm(dim = -1)
        mov = rearrange((dg > dg.median().clamp(min = 1e-4)).nonzero(), 'n 1 -> n')
        k_mov = int(batch_size * 0.65)
        idx = cat((mov[:k_mov], arange(batch_size - k_mov, device = self.device))) if mov.numel() >= k_mov else arange(batch_size, device = self.device)
        return s_cur[idx], g_fut[idx]

    def sample_win_windows(self, n: int, horizon: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        ws, wr, wd, mask = torch.zeros(n, horizon + 1, self.state_dim), torch.zeros(n, horizon), torch.ones(n, horizon), torch.zeros(n, horizon)
        for i in range(n):
            s, _, r, d = self.win_eps[int(np.random.randint(len(self.win_eps)))]
            k = min(len(r), horizon)
            start = 0 if len(r) <= horizon else ((len(r) - horizon) if np.random.rand() < 0.75 else int(np.random.randint(len(r) - horizon + 1)))
            ws[i, :k + 1], wr[i, :k], wd[i, :k], mask[i, :k], ws[i, k + 1:] = s[start:start + k + 1], r[start:start + k], d[start:start + k], 1., s[-1:]
        return tuple(t.to(self.device) for t in (ws, wr, wd, mask))

def train_contrastive_steps(crl_net: ContrastiveValueNet, opt, mem: SparseMemory, steps: int, device: torch.device):
    if mem.size < 16:
        return
    crl_net.train()
    labels = arange(512, device = device)
    for _ in range(steps):
        s_cur, g_fut = mem.sample_crl_pairs(512)
        logits = -torch.cdist(crl_net.phi(s_cur), crl_net.psi(g_fut))
        step_opt(opt, 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)), crl_net.parameters(), clip = 5.)

def train_win_net_steps(win_net: BinaryWinNet, opt, mem: SparseMemory, task_buf: ReplayBuffer, goal_feat: Callable, dim_goal: int, steps: int, batch_size: int, max_steps: int, device: torch.device):
    if not mem.win_states or task_buf.num_episodes < 4:
        return
    win_net.train()
    with torch.no_grad():
        pos = goal_feat(stack(list(mem.win_states)).to(device))
        hard_neg = goal_feat(cat(list(mem.hard_negs)).to(device)) if mem.hard_negs else None

    jitter = max(0.0015, 0.006 * (1. - min(1., len(mem.win_states) / 48.)))
    n_pos = max(16, int(batch_size * 0.15))
    n_hard = int(batch_size * 0.35) if (exists(hard_neg) and len(hard_neg) >= 8) else 0
    mix = [(0.75, dict(max_age = 384 * max_steps)), (0.25, dict())]

    for _ in range(steps):
        x_pos = pos[torch.randint(0, len(pos), (n_pos,), device = device)] + jitter * torch.randn(n_pos, dim_goal, device = device)
        rep = sample_buf(task_buf, batch_size - n_pos - n_hard, device, timestep_level = True, mixture = mix, fields = ('next_state', 'done'))
        with torch.no_grad():
            rep_feat = goal_feat(rep.next_state)
        x_neg, y_neg = (cat((hard_neg[torch.randint(0, len(hard_neg), (n_hard,), device = device)], rep_feat)), cat((torch.zeros(n_hard, device = device), rep.done))) if n_hard > 0 else (rep_feat, rep.done)
        step_opt(opt, win_net.bce_loss(cat((x_pos, x_neg)), cat((torch.ones(n_pos, device = device), y_neg))), win_net.parameters(), clip = 2.)

def train_real_critic_steps(task_sm: SuperMimic, task_critic: TwinCritic, opt, mem: SparseMemory, task_buf: ReplayBuffer, steps: int, batch_size: int, max_steps: int, device: torch.device, *, win_frac: float = 0.25):
    task_critic.train()
    n_win = max(16, int(batch_size * win_frac))
    mix = [(0.65, dict(max_age = 384 * max_steps)), (0.35, dict())]
    for _ in range(steps):
        ws, wr, wd, wmask = mem.sample_win_windows(n_win, 20)
        rep = sample_buf(task_buf, batch_size - n_win, device, horizon = 20, mixture = mix, replacement = True, fields = ('state', 'next_state', 'reward', 'done'))
        update_critic(task_sm, task_critic, opt, cat((ws, cat((rep.state, rep.next_state[:, -1:]), dim = 1))), cat((wr, rep.reward)), pred_terminal = cat((wd, rep.done)), mask = cat((wmask, torch.ones_like(rep.reward))))

def pretrain_no_emp(
    pusht3d: bool = False, env: str = 'pusht2d', x_jepa_dir: str = '../x-jepa', out_dir: str = '', device: str = 'auto',
    target_env_steps: int | None = None, wm_updates: int | None = None, wm_dim_hidden: int | None = None, batch_size: int = 256,
    num_workers: int = 8, envs_per_worker: int = 2, action_scale: tuple[float, float, float] = (0.45, 0.45, 0.05),
    seed: int = 42, _backend = None
):
    """Matched Without-Empowerment Stage-1 pretraining using smooth random actions."""
    env_name = resolve_env(env, pusht3d)
    out_dir = out_dir or default_run_paths(env_name)['stage1_no_emp']

    with open_run(env_name, out_dir, device, seed, backend = _backend, x_jepa_dir = x_jepa_dir, num_workers = num_workers, envs_per_worker = envs_per_worker, action_scale = action_scale) as (dev, backend, out_path):
        spec = backend.spec
        target_env_steps = default(target_env_steps, 224_000 if env_name == 'pusht3d' else 522_240)
        wm_updates = default(wm_updates, 1900 if env_name == 'pusht3d' else 2220)
        wm_dim_hidden = default(wm_dim_hidden, spec.wm_hidden)

        ep_len = 64
        num_eps = math.ceil(target_env_steps / ep_len)
        all_obs, all_act = backend.collect_random_rollouts(num_eps, ep_len, device = dev, seed = seed, chunk_size = min(1024, num_eps), env_device = str(dev))
        delta_s = (all_obs[:, 1:] - all_obs[:, :-1]).norm(dim = -1)
        moved = delta_s > float(torch.quantile(rearrange(delta_s, 'b t -> (b t)'), 0.85))

        with tempfile.TemporaryDirectory(prefix = 'no_emp_wm_') as tmp:
            buf = make_buffer(Path(tmp) / 'buf', all_obs.shape[0], ep_len, wm_fields(spec.state_dim, spec.action_dim))
            store_episodes(buf, all_obs, all_act, step_fields = dict(contacts = rearrange(moved.float(), 'b t -> b t 1'), has_moved = moved))

            wm = make_world_model(spec.state_dim, spec.action_dim, dim_hidden = wm_dim_hidden).to(dev)
            trainer = WorldModelTrainer(wm, lr = 1e-3, weight_decay = 1e-3, max_grad_norm = 1., lr_end = 2.5e-4, total_steps = wm_updates)
            fit_wm(trainer, buf, wm_updates, batch_size = batch_size, horizon = 10, mixture = [(0.45, dict(filter_fields = dict(has_moved = True), window_filter_mode = 'any')), (0.55, dict())], device = dev)

            h10 = eval_wm_h10(backend, wm, backend.build_heldout_push_tasks(seed = 999), dev)
            out_ckpt, total_steps = out_path / 'wm_checkpoint.pt', all_obs.shape[0] * ep_len
            torch.save(dict(env = spec.name, state_dim = spec.state_dim, action_dim = spec.action_dim, num_wm_members = 3, wm_dim_hidden = wm_dim_hidden, wm_depth = 3, world_model = wm.state_dict(), env_steps = total_steps, h10 = h10), out_ckpt)
            print(f'Saved Without-Empowerment WM ({total_steps:,} steps, H10={h10["h10_blk"]}{spec.dist_unit} / {h10["h10_rot_deg"]}deg)', flush = True)
            return dict(out = str(out_ckpt), h10 = h10)

def train_task(
    use_empowerment: bool = True, pusht3d: bool = False, env: str = 'pusht2d', sea_ckpt: str = '', no_emp_wm_ckpt: str = '',
    x_jepa_dir: str = '../x-jepa', out_dir: str = '', device: str = 'auto', win_cov: float | None = None,
    target_sr: float = 95., max_cycles: int = 40, max_env_steps: int = 0, cold_start_eps: int | None = None,
    cold_start_steps: int = 120, eval_tasks: int | None = None, max_steps: int = 80, task_dim_hidden: int | None = None,
    batch_size: int = 256, start_mode: str = 'docking', num_workers: int = 8, envs_per_worker: int = 2,
    action_scale: tuple[float, float, float] = (0.45, 0.45, 0.05), seed: int = 42, _backend = None, return_evals: bool = False
):
    """Stage 2: Zero-custom-geometry binary-sparse PushT solver (WM + Critic + Policy + Value-Net Guided CEM)."""
    env_name = resolve_env(env, pusht3d)
    slug, paths = 'emp' if use_empowerment else 'no_emp', default_run_paths(env_name)
    sea_ckpt = sea_ckpt or f'{paths["stage1_sea"]}/checkpoint.pt'
    no_emp_wm_ckpt = no_emp_wm_ckpt or f'{paths["stage1_no_emp"]}/wm_checkpoint.pt'
    out_dir = out_dir or paths[f'task_{slug}']

    with open_run(env_name, out_dir, device, seed, backend = _backend, x_jepa_dir = x_jepa_dir, num_workers = num_workers, envs_per_worker = envs_per_worker, action_scale = action_scale, start_mode = start_mode) as (dev, backend, out_path):
        spec = backend.spec
        win_cov = default(win_cov, spec.win_cov)
        cold_start_eps = default(cold_start_eps, spec.cold_start_eps)
        eval_tasks = default(eval_tasks, spec.eval_tasks)
        task_dim_hidden = default(task_dim_hidden, spec.stage2_hidden)
        state_dim, action_dim, discount = spec.state_dim, spec.action_dim, 0.97

        sea_bundle, world_model, num_wm, comp, dim_goal, arm_label = load_stage2_world_model(use_empowerment, sea_ckpt, no_emp_wm_ckpt, backend, dev)
        goal_feat = (lambda s: comp.encode_detached(s)) if exists(comp) else (lambda s: s)
        goal_feat_diff = (lambda s: comp.encode(s)) if exists(comp) else (lambda s: s)

        wm_trainer = WorldModelTrainer(world_model, lr = spec.stage2_wm_lr, weight_decay = 1e-3, max_grad_norm = 1., lr_end = spec.stage2_wm_lr * 0.2, total_steps = max(1, max_cycles * spec.stage2_wm_updates))
        win_net = BinaryWinNet(dim_goal, dim_hidden = task_dim_hidden).to(dev)
        crl_net = ContrastiveValueNet(state_dim, dim_goal).to(dev)
        task_actor = BetaActor(state_dim, action_dim, dim_hidden = task_dim_hidden, depth = 3).to(dev)
        task_critic = TwinCritic(state_dim, dim_hidden = task_dim_hidden, depth = 2).to(dev)

        def sparse_rew(next_s: Tensor, refs, **_) -> Tensor:
            win_zg, s_init, w_crl = refs['win_zg'], refs['s_init'], float(refs.get('w_crl', 0.5))
            with frozen(win_net, eval = True), frozen(crl_net, eval = True):
                rew = float(refs.get('w_win', 1.)) * win_net.prob(goal_feat_diff(next_s))
                if exists(win_zg) and win_zg.shape[0] > 0 and w_crl > 0.:
                    vals = crl_net.value_from_zg(cat((rearrange(s_init, 'b d -> b 1 d'), next_s), dim = 1), win_zg)
                    rew = rew + w_crl * 0.15 * (discount * vals[:, 1:] - vals[:, :-1])
            return rew

        def sparse_term(next_s: Tensor, _refs = None) -> Tensor:
            with frozen(win_net, eval = True):
                return win_net.prob(goal_feat_diff(next_s))

        task_sm = make_supermimic(task_actor, world_model, task_critic, dev, reward_fn = sparse_rew, termination_fn = sparse_term, discount_factor = discount, epistemic_penalty_weight = spec.unc_weight if num_wm > 1 else 0.)

        win_opt = AdamW(win_net.parameters(), lr = 1e-3, weight_decay = 1e-4)
        crl_opt = AdamW(crl_net.parameters(), lr = 1e-3, weight_decay = 1e-4)
        actor_opt = AdamW(task_actor.parameters(), lr = 5e-4, betas = (0.9, 0.95), weight_decay = 1e-5)
        critic_opt = AdamW(task_critic.parameters(), lr = 1e-3, weight_decay = 1e-5)
        actor_sch = CosineAnnealingLR(actor_opt, T_max = max(1, max_cycles * 44), eta_min = 1e-4)

        test_push, eval_init = backend.build_heldout_push_tasks(seed = 999), backend.build_tasks(eval_tasks, seed = 2025)
        max_ep_len = max(max_steps, cold_start_steps)
        mem = SparseMemory(2048, max_ep_len, state_dim, dim_goal, goal_feat, dev)
        fields = wm_fields(state_dim, action_dim, with_task = True)
        wm_mix = [(0.55, dict(filter_fields = dict(has_moved = True), window_filter_mode = 'any')), (0.45, dict())]

        with tempfile.TemporaryDirectory(prefix = f'sea_sm_sparse_{env_name}_') as tmp:
            task_buf = make_buffer(Path(tmp) / 'task_buf', 4096, max_ep_len, fields)
            ret_buf = make_buffer(Path(tmp) / 'ret_buf', 1024, max_ep_len, fields)

            @torch.no_grad()
            def win_goal_embeds(max_k: int = 128) -> Tensor | None:
                if not mem.win_states:
                    return None
                with temp_eval(crl_net):
                    return crl_net.psi(goal_feat(stack(list(mem.win_states)[-max_k:]).to(dev)))

            explore_fn = lambda: (lambda b, s: ExplorePolicy(b, action_dim, sea_bundle = sea_bundle, device = dev, pot_k = spec.pot_k, skill_k = 24, rand_hold = spec.rand_hold, seed = s))
            reactive_fn = lambda deterministic = True, det_frac = 0.: (lambda b, _s: make_reactive_policy(task_actor, b, deterministic = deterministic, det_frac = det_frac, device = dev))
            cem_fn = lambda win_zg, **kw: (lambda b, s: ValueCEMPolicy(b, action_dim, world_model, win_net, task_sm.target_critic, crl_net, win_zg, len(mem.win_states), task_actor if len(mem.win_eps) >= 6 else None, sea_bundle, dev, win_feat_fn = goal_feat, horizon = spec.cem_horizon, stag_thresh = spec.stag_thresh, rand_hold = spec.rand_hold, discount = discount, unc_weight = spec.unc_weight, seed = s, **kw))

            start_time, env_steps, crl_ready = time.perf_counter(), 0, False

            def collect(num_eps: int, policy_factory, task_seed: int, roll_seed: int, *, ep_steps: int = max_steps, to_ret: bool = False):
                nonlocal env_steps
                res = backend.rollout_sparse(backend.build_tasks(num_eps, task_seed), policy_factory, device = dev, win_cov = win_cov, max_steps = ep_steps, seed = roll_seed)
                mem.ingest(res, task_buf, ret_buf, to_ret = to_ret)
                env_steps += res['env_steps']

            def run_eval(cyc: int, *, return_trajs: bool = False):
                h10 = eval_wm_h10(backend, world_model, test_push, dev)
                rkw = dict(device = dev, win_cov = win_cov, max_steps = max_steps, seed = seed, return_trajs = return_trajs)
                pi_ev = backend.rollout_sparse(eval_init, reactive_fn(True), **rkw)
                win_zg = win_goal_embeds()
                cem_ev = backend.rollout_sparse(eval_init, cem_fn(win_zg), **rkw) if (exists(win_zg) and len(mem.win_states) >= 2) else pi_ev

                pw, vw, vn = 0., 0., 0.
                if mem.win_states:
                    with torch.no_grad(), temp_eval(win_net), temp_eval(task_critic):
                        ws_t = stack(list(mem.win_states)[-128:]).to(dev)
                        pw, vw = round(float(win_net.prob(goal_feat(ws_t)).mean()), 3), round(float(task_critic(ws_t).mean()), 3)
                        vn = round(float(task_critic(pi_ev['obs_seq'][:, 0].to(dev)).mean()), 3)

                row = dict(cycle = cyc, env_steps = env_steps, **h10, **{f'pi_{k}': v for k, v in summarize_sparse(pi_ev).items()}, **{f'cem_{k}': v for k, v in summarize_sparse(cem_ev).items()}, total_wins = mem.total_wins, p_win_pos = pw, v_win_mean = vw, v_neg_mean = vn)
                print(f'{cyc:3d} | {env_steps:7d} | H10={row["h10_blk"]:4.2f}{spec.dist_unit} | piSR={row["pi_sr_pct"]:5.1f}% (cov={row["pi_mean_cov"]*100:4.1f}%) | cemSR={row["cem_sr_pct"]:5.1f}% (ge90={row["cem_ge90_pct"]:4.1f}%, cov={row["cem_mean_cov"]*100:4.1f}%) | pw={pw:.2f} V={vw:.2f}/{vn:.2f} | wins={mem.total_wins:5d} | {time.perf_counter() - start_time:5.0f}s', flush = True)
                return (row, pi_ev, cem_ev) if return_trajs else row

            save_curves = lambda rs: plot_sparse_curves(rs, out_path / 'sparse_sr_over_time.png', win_cov = win_cov, target_sr = target_sr, dist_unit = spec.dist_unit, title_name = spec.title)
            print(f'\n=== Pure Binary-Sparse {spec.title} (cov>={win_cov:.2f}, Zero Geometry) | {arm_label} | M={num_wm}, dev={dev} ===', flush = True)
            rows = [run_eval(0)]
            save_curves(rows)

            for cyc in range(1, max_cycles + 1):
                if max_env_steps > 0 and env_steps >= max_env_steps:
                    break

                if len(mem.win_states) < 2:
                    collect(cold_start_eps, explore_fn(), seed + 500 + cyc * 97, seed + 700 + cyc, ep_steps = cold_start_steps, to_ret = True)
                    if mem.size >= 64:
                        train_contrastive_steps(crl_net, crl_opt, mem, 800 if not crl_ready else 180, dev)
                        crl_ready = True
                    if len(mem.win_states) >= 2:
                        train_win_net_steps(win_net, win_opt, mem, task_buf, goal_feat, dim_goal, 80, batch_size, max_steps, dev)
                        train_real_critic_steps(task_sm, task_critic, critic_opt, mem, task_buf, 48, batch_size, max_steps, dev, win_frac = 0.50)
                else:
                    collect(48, cem_fn(win_goal_embeds(), pop = 96, action_noise = 0.08, explore_stuck = True), seed + 1000 + cyc * 37, seed + 2000 + cyc)
                    if len(mem.win_eps) >= 4:
                        collect(48, reactive_fn(False, 0.25), seed + 3000 + cyc * 41, seed + 4000 + cyc)
                    collect(16, explore_fn(), seed + 5000 + cyc * 53, seed + 6000 + cyc, to_ret = True)

                    if task_buf.num_episodes >= 16:
                        n_ret = (spec.stage2_wm_updates // 3) if ret_buf.num_episodes >= 16 else 0
                        fit_wm(wm_trainer, task_buf, spec.stage2_wm_updates - n_ret, batch_size = batch_size, horizon = 10, mixture = wm_mix, device = dev)
                        fit_wm(wm_trainer, ret_buf, n_ret, batch_size = batch_size, horizon = 10, mixture = wm_mix, device = dev)

                    train_contrastive_steps(crl_net, crl_opt, mem, 180, dev)
                    train_win_net_steps(win_net, win_opt, mem, task_buf, goal_feat, dim_goal, 80, batch_size, max_steps, dev)
                    train_real_critic_steps(task_sm, task_critic, critic_opt, mem, task_buf, 48, batch_size, max_steps, dev, win_frac = 0.25)

                    win_zg = win_goal_embeds()
                    w_crl_bptt = 1. - 0.72 * min(1., len(mem.win_states) / 16.)
                    win_obs, win_act = cat([e[0][:-1] for e in mem.win_eps])[-40_000:], cat([e[1] for e in mem.win_eps])[-40_000:]

                    task_actor.train()
                    for _ in range(44):
                        s0 = sample_buf(task_buf, batch_size, dev, timestep_level = True, fields = ('state',)).state
                        roll = task_sm(s0, references = dict(s_init = s0, win_zg = win_zg, w_win = 1., w_crl = w_crl_bptt), num_rollout_timesteps = spec.bptt_horizon)
                        loss = task_sm.actor_loss(roll.rewards, pred_terminal = roll.terminals, final_state = roll.states[:, -1], uncertainties = roll.uncertainties, actions = roll.actions) - 0.005 * task_actor.entropy(roll.states[:, :-1].detach()).mean()
                        if len(win_obs) >= 32:
                            bc_idx = torch.randint(0, len(win_obs), (batch_size,))
                            loss = loss + 0.60 * (task_actor.mean_action(win_obs[bc_idx].to(dev)) - win_act[bc_idx].to(dev)).square().mean()
                        step_opt(actor_opt, loss, task_actor.parameters(), sch = actor_sch)

                        with torch.no_grad():
                            p_imag = sparse_term(roll.states[:, 1:].detach())
                        imag_rew = (p_imag - 0.25 * task_sm.epistemic_penalty_weight * roll.uncertainties.detach()).clamp(min = 0.) if (exists(roll.uncertainties) and task_sm.epistemic_penalty_weight > 0.) else p_imag
                        update_critic(task_sm, task_critic, critic_opt, roll.states, imag_rew, pred_terminal = p_imag)

                row = run_eval(cyc)
                rows.append(row)
                save_curves(rows)
                (out_path / 'task_results.json').write_text(json.dumps(dict(env = spec.name, dist_unit = spec.dist_unit, title_name = spec.title, arm = arm_label, use_empowerment = use_empowerment, win_cov = win_cov, target_sr = target_sr, rows = rows, elapsed_sec = round(time.perf_counter() - start_time, 1)), indent = 2))

                if (row['cem_sr_pct'] > target_sr if target_sr < 100. else row['cem_sr_pct'] >= 100.) and max_env_steps <= 0:
                    print(f'>>> SOLVED! Value-Net Guided CEM hit {row["cem_sr_pct"]:.1f}% > {target_sr:.1f}% SR at {env_steps:,} steps (cycle {cyc})!', flush = True)
                    break

            _, last_pi, last_cem = run_eval(rows[-1]['cycle'], return_trajs = True)
            backend.render_rollouts(eval_init, last_cem, out_path / f'sparse_value_cem_{slug}', title = f'{spec.title} | {arm_label} Value-Net CEM (SR={rows[-1]["cem_sr_pct"]:.1f}%)', seed = seed, win_cov = win_cov)
            backend.render_rollouts(eval_init, last_pi, out_path / f'sparse_pi_task_{slug}', title = f'{spec.title} | {arm_label} Reactive pi_task (SR={rows[-1]["pi_sr_pct"]:.1f}%)', seed = seed, win_cov = win_cov)

            torch.save(dict(env = spec.name, state_dim = state_dim, action_dim = action_dim, use_empowerment = use_empowerment, win_cov = win_cov, task_dim_hidden = task_dim_hidden, world_model = world_model.state_dict(), win_net = win_net.state_dict(), crl_net = crl_net.state_dict(), task_actor = task_actor.state_dict(), task_critic = task_critic.state_dict(), rows = rows), out_path / 'task_checkpoint.pt')
            print(f'Saved {arm_label} results & MP4/GIF videos to {out_path} ({time.perf_counter() - start_time:.1f}s)', flush = True)
            return (rows, eval_init, last_pi, last_cem) if return_evals else rows

def compare(emp_json: str = '', no_emp_json: str = '', out_png: str = '', pusht3d: bool = False, env: str = 'pusht2d'):
    env_name = resolve_env(env, pusht3d)
    paths = default_run_paths(env_name)
    emp = json.loads(Path(emp_json or f'{paths["task_emp"]}/task_results.json').read_text())
    no_emp_p = Path(no_emp_json or f'{paths["task_no_emp"]}/task_results.json')
    no_emp = json.loads(no_emp_p.read_text()) if no_emp_p.exists() else None
    spec = SPEC_3D if env_name == 'pusht3d' else SPEC_2D
    out_png = out_png or paths['compare_png']
    plot_sparse_curves(emp['rows'], Path(out_png), no_emp_rows = no_emp['rows'] if exists(no_emp) else None, win_cov = float(emp.get('win_cov', 0.85)), target_sr = float(emp.get('target_sr', 95.)), dist_unit = emp.get('dist_unit', spec.dist_unit), title_name = emp.get('title_name', spec.title))
    print(f'Rendered comparison chart to {out_png}', flush = True)

def run(
    pusht3d: bool = False, env: str = 'pusht2d', x_jepa_dir: str = '../x-jepa', out_dir: str = '', device: str = 'auto',
    rounds: int | None = None, max_cycles: int = 40, target_sr: float = 95., win_cov: float | None = None, start_mode: str = 'docking',
    num_workers: int = 8, envs_per_worker: int = 2, action_scale: tuple[float, float, float] = (0.45, 0.45, 0.05), seed: int = 42
):
    """End-to-end SEA vs Without-Empowerment benchmark: >95% SR policy videos + comparison curves (2D or 3D PushT)."""
    env_name = resolve_env(env, pusht3d)
    root = Path(out_dir or default_run_paths(env_name)['root'])
    sea_dir, no_emp_dir, emp_dir, base_dir = root / 'stage1_sea', root / 'stage1_no_emp', root / 'task_sea', root / 'task_no_emp'

    with make_backend(env_name, x_jepa_dir = x_jepa_dir, num_workers = num_workers, envs_per_worker = envs_per_worker, action_scale = action_scale, start_mode = start_mode) as backend:
        rounds_eff, win_cov_eff = default(rounds, backend.spec.rounds), default(win_cov, backend.spec.win_cov)
        common = dict(env = env_name, x_jepa_dir = x_jepa_dir, device = device, seed = seed, _backend = backend)
        task_kw = dict(**common, win_cov = win_cov_eff, target_sr = target_sr, max_cycles = max_cycles, return_evals = True)

        sea_hist = train(out_dir = str(sea_dir), rounds = rounds_eff, **common)
        pretrain_no_emp(out_dir = str(no_emp_dir), target_env_steps = max(1024, sea_hist[-1]['env_steps']), wm_updates = 300 + rounds_eff * 16, **common)
        emp_rows, eval_init, emp_pi, emp_cem = train_task(use_empowerment = True, sea_ckpt = str(sea_dir / 'checkpoint.pt'), out_dir = str(emp_dir), **task_kw)
        base_rows, _, _, base_cem = train_task(use_empowerment = False, no_emp_wm_ckpt = str(no_emp_dir / 'wm_checkpoint.pt'), out_dir = str(base_dir), max_env_steps = max(1, emp_rows[-1]['env_steps']), **task_kw)

        curves_png = root / 'sea_vs_baseline_curves.png'
        compare(str(emp_dir / 'task_results.json'), str(base_dir / 'task_results.json'), str(curves_png), env = env_name)

        if env_name == 'pusht3d':
            pick4 = backend.p3d.pick_indices(emp_cem['max_cov'], count = 4, max_quantile = 0.75)
            backend.render_side_by_side(eval_init, [('Without Empowerment CEM', base_cem), ('With SEA: Reactive pi_task', emp_pi), ('With SEA: Value-Net CEM', emp_cem)], pick4, f'PushT3D Side-by-Side (cov >= {win_cov_eff:.2f})', root / 'side_by_side', seed = seed, win_cov = win_cov_eff)

        print(f'=== Done ({env_name}) | SEA: {emp_rows[-1]["cem_sr_pct"]:.1f}% CEM / {emp_rows[-1]["pi_sr_pct"]:.1f}% pi vs Baseline: {base_rows[-1]["cem_sr_pct"]:.1f}% CEM / {base_rows[-1]["pi_sr_pct"]:.1f}% pi ===\nVideos: {emp_dir / "sparse_value_cem_emp.mp4"} , {emp_dir / "sparse_pi_task_emp.mp4"} | Curves: {curves_png}', flush = True)

if __name__ == '__main__':
    commands = dict(run = run, train = train, task = train_task, pretrain_no_emp = pretrain_no_emp, compare = compare)
    fire.Fire(commands if (len(sys.argv) > 1 and sys.argv[1] in commands) else run)
