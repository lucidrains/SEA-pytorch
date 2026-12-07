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
# ]
# [tool.uv.sources]
# SEA-pytorch = { path = ".", editable = true }
# supermimic-pytorch = { path = "../supermimic-pytorch", editable = true }
# ///

from __future__ import annotations

# Scaling Empowered Agents (SEA, arXiv:2610.13002) with SuperMimic on Faster PushT
#   - Clean WorldModelEnsemble + TwinCritic + BetaActor substitute for SAC
#   - Zero custom geometry: only binary sparse reward r = 1[cov >= win_cov], WM, and SEA empowerment
#   - CLI: `uv run train_sea_supermimic_wm_pusht.py` (full SEA vs Baseline + >95% SR video + curves)
#          subcommands: `run`, `train`, `pretrain_no_emp`, `task`, `compare`

import os
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

import json, math, sys, tempfile, time
from collections import deque
from collections.abc import Callable
from pathlib import Path

import fire, imageio.v2 as imageio, matplotlib, numpy as np
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
from torch import nn, arange, cat, stack, tensor, Tensor
from torch.nn import Module, ModuleList, SiLU, init
import torch.nn.functional as F
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

import einx
from einops import rearrange, repeat
from mean_conc_beta import Beta as MeanConcBeta
from memmap_replay_buffer import ReplayBuffer
from torch_einops_utils import batched_index_select, device_dtype as dd, exclusive_cumprod, frozen, temp_eval, trainable_parameters
from x_mlps_pytorch.normed_mlp import MLP as NormedMLP
from SEA_pytorch import CEMPlanner, SkillClassifier, StateCompressor, effective_reward, estimate_empowerment, sample_skills, sample_truncated_geometric
from supermimic_pytorch import Critic, SuperMimic, WorldModel, WorldModelEnsemble, WorldModelTrainer

# constants

ACTION_DIM, STATE_DIM = 2, 8
GOAL_TH = math.pi / 4.0
GOAL_COM = (256.0 - 45.0 * math.sin(GOAL_TH), 256.0 + 45.0 * math.cos(GOAL_TH))
WM_FIELDS = dict(state = ('float', STATE_DIM), action = ('float', ACTION_DIM), next_state = ('float', STATE_DIM), contacts = ('float', 1), has_moved = ('bool', (), False))
TASK_FIELDS = {**WM_FIELDS, 'reward': ('float', ()), 'done': ('float', ())}
WM_FIT_FIELDS = ('state', 'action', 'next_state', 'contacts')

# helpers

def exists(v):
    return v is not None
def default(v, d):
    return v if exists(v) else d
def l2norm(t: Tensor, dim: int = -1) -> Tensor:
    return F.normalize(t, dim = dim)

def setup_run(x_jepa_dir: str, out_dir: str, device: str, seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu') if device == 'auto' else device)
    if (p := str(Path(x_jepa_dir).expanduser().resolve())) not in sys.path:
        sys.path.insert(0, p)
    import env_faster_pusht as fp_mod
    (out_path := Path(out_dir)).mkdir(parents = True, exist_ok = True)
    return dev, fp_mod, out_path

def step_opt(opt, loss: Tensor, params, *, clip: float | None = 1.0, sch = None):
    opt.zero_grad()
    loss.backward()
    if exists(clip):
        nn.utils.clip_grad_norm_(params, clip)
    opt.step()
    if exists(sch):
        sch.step()

def make_buffer(path: Path, max_eps: int, max_t: int, fields: dict, meta_fields: dict | None = None) -> ReplayBuffer:
    return ReplayBuffer(path, max_episodes = max_eps, max_timesteps = max_t, fields = fields, meta_fields = meta_fields, circular = True, overwrite = True, track_write_step = True, flush_every_store_step = max_t)
def sample_buf(buf: ReplayBuffer, n: int, device: torch.device, *, to_named_tuple = True, **kwargs):
    return buf.sample(n, fallback_on_empty = True, to_named_tuple = to_named_tuple, device = device, **kwargs)
def store_episodes(buf: ReplayBuffer, states: Tensor, actions: Tensor, *, step_fields: dict[str, Tensor], meta: dict | None = None):
    with buf.batched_episode(batch_size = actions.shape[0], **(meta or {})):
        for t in range(actions.shape[1]):
            buf.store_batch(state = states[:, t], action = actions[:, t], next_state = states[:, t + 1], **{k: v[:, t] for k, v in step_fields.items()})
def fit_wm(trainer: WorldModelTrainer, buf: ReplayBuffer, steps: int, *, batch_size: int, horizon: int, mixture: list, device: torch.device):
    if steps > 0:
        trainer.fit(buf, steps, batch_size = batch_size, horizon = horizon, fields = WM_FIT_FIELDS, sample_kwargs = dict(mixture = mixture, fallback_on_empty = True), device = device)
def make_supermimic(actor: Module, world_model: Module, critic: Module, device: torch.device, **kwargs) -> SuperMimic:
    return SuperMimic(actor = actor, world_model = world_model, critic = critic, structured_critic = True, use_ema_critic = True, critic_ema_decay = 0.98, use_median_grad_clip = True, median_grad_clip_mult = 10.0, **kwargs).to(device)
def update_critic(sm: SuperMimic, critic: Module, opt, states: Tensor, rewards: Tensor, **kwargs):
    step_opt(opt, sm.critic_loss(states, rewards, lam = 0.95, **kwargs), trainable_parameters(critic))
    sm.update_ema()

# environment & benchmarks

class RawPushTEnv:
    """Task-blind Faster PushT exposing raw 8D state [agent_xy, block_com_xy, cos, sin, agent_vel]."""
    def __init__(self, fp_mod, num_envs: int, *, step_scale: float = 40.0, seed: int | None = None, env_device: str = 'cpu'):
        self.num_envs, self.step_scale = num_envs, step_scale
        self.env = fp_mod.PushTEnv(num_envs = num_envs, obs_type = 'state', max_episode_steps = 1000, auto_reset = False, solver = 'jacobi', solver_iterations = 4, seed = seed, device = str(env_device))
    def raw_state(self) -> Tensor:
        e, th = self.env, self.env.block_theta
        return cat((e.agent_pos / 256.0 - 1.0, e._cog() / 256.0 - 1.0, th.cos()[:, None], th.sin()[:, None], e.agent_vel / 256.0), dim = -1)
    @torch.no_grad()
    def reset(self, seed: int | None = None, reset_to_state: np.ndarray | None = None):
        self.env.reset(seed = seed, options = {'reset_to_state': reset_to_state} if exists(reset_to_state) else None)
    @torch.no_grad()
    def step(self, action: Tensor):
        a = action.to(**dd(self.env.agent_pos)).clamp(-1.0, 1.0)
        self.env.step((self.env.agent_pos + a * self.step_scale).clamp(18.0, 494.0))
    @torch.no_grad()
    def rollout(self, steps: int, action_fn: Callable[[int, Tensor], Tensor]) -> tuple[Tensor, Tensor]:
        obs, act = torch.empty(self.num_envs, steps + 1, STATE_DIM), torch.empty(self.num_envs, steps, ACTION_DIM)
        obs[:, 0] = (state := self.raw_state()).cpu()
        for t in range(steps):
            action = action_fn(t, state)
            self.step(action)
            act[:, t], obs[:, t + 1] = action.cpu(), (state := self.raw_state()).cpu()
        return obs, act

def build_docking_tasks(num_tasks: int = 40, seed: int = 2025) -> np.ndarray:
    """Environment-side green-T start generator for PushT evaluation and training."""
    rng, goal_com, states = np.random.default_rng(seed), np.array(GOAL_COM, dtype = np.float64), []
    for i in range(num_tasks):
        ang = (2.0 * math.pi * i / num_tasks) + rng.uniform(-0.18, 0.18)
        cog = np.clip(goal_com + rng.uniform(45.0, 135.0) * np.array([math.cos(ang), math.sin(ang)]), 130.0, 382.0)
        th = GOAL_TH + rng.uniform(-1.35, 1.35)
        pos = cog - np.array([-45.0 * math.sin(th), 45.0 * math.cos(th)])
        ag_ang = math.atan2(goal_com[1] - cog[1], goal_com[0] - cog[0]) + math.pi + (rng.uniform(-0.55, 0.55) if i % 2 == 0 else rng.uniform(-1.6, 1.6))
        agent = np.clip(cog + rng.uniform(72.0, 110.0) * np.array([math.cos(ag_ang), math.sin(ag_ang)]), 40.0, 472.0)
        states.append([agent[0], agent[1], pos[0], pos[1], th])
    return np.asarray(states, dtype = np.float32)

@torch.no_grad()
def build_heldout_push_tasks(fp_mod, *, num_tasks: int = 64, rollout_len: int = 16, step_scale: float = 40.0, seed: int = 999) -> dict:
    """Passive held-out push trajectories for measuring 10-step world-model contact accuracy."""
    rng = np.random.default_rng(seed)
    cog = rng.uniform(155.0, 355.0, size = (num_tasks, 2))
    th, phi = rng.uniform(-math.pi, math.pi, size = num_tasks), rng.uniform(-math.pi, math.pi, size = num_tasks)
    pos = cog - np.stack((-45.0 * np.sin(th), 45.0 * np.cos(th)), axis = -1)
    agent = np.clip(cog - rng.uniform(68.0, 100.0, size = (num_tasks, 1)) * np.stack((np.cos(phi), np.sin(phi)), axis = -1), 40.0, 472.0)
    env = RawPushTEnv(fp_mod, num_tasks, step_scale = step_scale, seed = seed)
    env.reset(seed = seed, reset_to_state = np.concatenate((agent, pos, th[:, None]), axis = -1).astype(np.float32))
    phi_t, curve = tensor(phi, dtype = torch.float32), tensor(rng.uniform(-0.35, 0.35, size = (num_tasks, 1)), dtype = torch.float32)
    pv, perp = stack((phi_t.cos(), phi_t.sin()), dim = -1), stack((-phi_t.sin(), phi_t.cos()), dim = -1)
    return dict(zip(('obs', 'act'), env.rollout(rollout_len, lambda t, _: ((env.env._cog() + l2norm(pv + curve * perp * (t / max(1, rollout_len))) * 85.0 - env.env.agent_pos) / step_scale).clamp(-1.0, 1.0))))

# unsupervised sea state compressor

class SpectralClip(Module):
    def __init__(self, weight: Tensor, max_norm: float = 0.8, n_iters: int = 2):
        super().__init__()
        self.max_norm, self.n_iters = float(max_norm), n_iters
        w = weight.reshape(weight.shape[0], -1)
        self.register_buffer('_u', l2norm(torch.randn(w.shape[0], **dd(weight)), dim = 0))
        self.register_buffer('_v', l2norm(torch.randn(w.shape[1], **dd(weight)), dim = 0))
    def forward(self, weight: Tensor) -> Tensor:
        w = weight.reshape(weight.shape[0], -1)
        if self.training:
            with torch.no_grad():
                u, v = self._u, self._v
                for _ in range(self.n_iters):
                    v = l2norm(w.T @ u, dim = 0)
                    u = l2norm(w @ v, dim = 0)
                self._u.copy_(u)
                self._v.copy_(v)
        sigma = (self._u.clone() @ (w @ self._v.clone())).abs()
        return weight / sigma.clamp(min = self.max_norm) * self.max_norm

class ReZeroMLP(Module):
    def __init__(self, dim_in: int, dim_hidden: int, dim_out: int, *, depth: int = 2, max_spectral_norm: float | None = None, orthogonal_skip_gain: float | None = None):
        super().__init__()
        def linear(di: int, do: int, bias: bool = True, gain: float | None = None) -> nn.Linear:
            layer = nn.Linear(di, do, bias = bias)
            if exists(gain):
                init.orthogonal_(layer.weight, gain = gain)
            if exists(max_spectral_norm):
                nn.utils.parametrize.register_parametrization(layer, 'weight', SpectralClip(layer.weight, max_spectral_norm))
            return layer
        self.skip, layers, dim = linear(dim_in, dim_out, bias = False, gain = orthogonal_skip_gain), [], dim_in
        for _ in range(depth):
            layers.extend((linear(dim, dim_hidden), SiLU()))
            dim = dim_hidden
        self.mlp, self.alpha = nn.Sequential(*layers, linear(dim, dim_out)), nn.Parameter(torch.zeros(()))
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
    def __init__(self, mean: Tensor, std: Tensor, dim_in: int = STATE_DIM, dim_latent: int = 8, dim_hidden: int = 128):
        super().__init__()
        self.register_buffer('mean', mean.clone())
        self.register_buffer('std', std.clamp(min = 1e-4).clone())
        self.head = ReZeroMLP(dim_in, dim_hidden, dim_latent, depth = 2, max_spectral_norm = 0.8)
    def forward(self, x: Tensor) -> Tensor:
        return self.head((x - self.mean) / self.std)

class StateBridge(Module):
    """Differentiably maps raw states -> frozen SEA slow latents h and policy obs cat(s, h)."""
    def __init__(self, comp: StateCompressor, dim_eff: int):
        super().__init__()
        comp.requires_grad_(False).eval()
        self.comp, self.dim_eff, self.dim_policy_state = comp, dim_eff, STATE_DIM + dim_eff
    def train(self, mode: bool = True):
        super().train(mode)
        self.comp.eval()
        return self
    def slow_latent(self, state: Tensor) -> Tensor:
        return self.comp.encode(state)
    def policy_state(self, state: Tensor) -> Tensor:
        return cat((state, self.comp.encode(state)), dim = -1)

def make_compressor(mean: Tensor, std: Tensor, dim_latent: int = 8) -> StateCompressor:
    return StateCompressor(GeneralStateEncoder(mean, std, STATE_DIM, dim_latent), dim_latent = dim_latent, dim_action = ACTION_DIM, obs_ndim = 1, regularizer = 'epiplexity', dynamics_loss_weight = 1.0, rollout_discount = 0.8, reg_weight = 0.10, l2norm_latent = False, eta = 20.0, mlp_reservoir_layers = 2)

def fit_state_compressor(env: RawPushTEnv, device: torch.device, *, skill_len: int = 50, dim_latent: int = 8, warmup_rounds: int = 12, steps: int = 1200):
    t0, horizon, rollout_len = time.perf_counter(), 4, skill_len + 10
    warm_obs, warm_act = collect_random_rollouts(env, warmup_rounds * env.num_envs, rollout_len, device = device)
    flat = warm_obs.reshape(-1, STATE_DIM)
    comp = make_compressor(flat.mean(0), flat.std(0), dim_latent).to(device)
    opt = AdamW(trainable_parameters(comp), lr = 3e-3, weight_decay = 1e-4)
    sch = CosineAnnealingLR(opt, T_max = max(1, steps), eta_min = 1e-5)
    weights = comp.rollout_discount ** arange(horizon, device = device)
    for _ in range(steps):
        ep, ts, lags = torch.randint(0, warm_obs.shape[0], (256,)), torch.randint(0, rollout_len - 3, (256,)), torch.randint(1, 5, (256,))
        obs_seq, act_seq = warm_obs[ep[:, None], ts[:, None] + arange(horizon + 1)].to(device), warm_act[ep[:, None], ts[:, None] + arange(horizon)].to(device)
        h_seq, h_lag = comp.encode(obs_seq), comp.encode(warm_obs[ep, ts + lags].to(device))
        pred_loss = (einx.mean('b h [d]', (comp.rollout(h_seq[:, 0], act_seq) - h_seq[:, 1:]).square()) * weights).sum(dim = -1).mean() / weights.sum()
        slow_loss = (h_lag - h_seq[:, 0]).square().sum(dim = -1).mean()
        energy_loss = 0.5 * (h_seq[:, 0].square().sum(dim = -1).mean() + h_lag.square().sum(dim = -1).mean())
        step_opt(opt, pred_loss - 0.10 * comp.regularizer(h_seq[:, 0], h_lag) + 20.0 * slow_loss + 0.20 * energy_loss, trainable_parameters(comp), clip = None, sch = sch)
    comp.eval()
    latents = comp.encode_detached(flat[torch.randperm(flat.shape[0])[:1500]].to(device)).cpu()
    _, sv, vh = torch.linalg.svd(latents - (mean := latents.mean(0)), full_matrices = False)
    sv /= math.sqrt(latents.shape[0])
    dim_eff = max(2, min(dim_latent, int((sv >= 0.25 * sv[0]).sum().item())))
    comp.encoder[1] = AffineProject(mean, (0.40 / sv[:dim_eff].clamp(min = 1e-4))[:, None] * vh[:dim_eff]).to(device)
    print(f'=== StateCompressor (d_lat={dim_latent} -> k={dim_eff}, sv={[round(x, 2) for x in sv.tolist()]}, {time.perf_counter() - t0:.1f}s) ===', flush = True)
    return comp, dim_eff, warm_obs, warm_act

# world model, policies, critics & sparse value nets

def make_world_model(*, num_members: int = 3, dim_hidden: int = 256, depth: int = 3) -> Module:
    create = lambda: WorldModel(dim_state = STATE_DIM, dim_action = ACTION_DIM, dim_sim_context = 0, dim_hiddens = (dim_hidden,) * depth, activation = SiLU(), normed_mlp = True, pred_residual_state = True, pred_terminal = False, pred_reward = False, num_contacts = 1, contact_loss_weight = 0.1, rollout_loss_decay = 0.95, state_noise_scale = 0.01, state_normalizer = True)
    return WorldModelEnsemble(create, num_members = num_members, rollout_mode = 'mean', bootstrap_resample = True) if num_members > 1 else create()

def skill_features(obs: Tensor, cond: Tensor, dim_eff: int, dim_skill: int) -> Tensor:
    h0, z = cond.split((dim_eff, dim_skill), dim = -1)
    if obs.ndim == 3 and h0.ndim == 2:
        h0, z = repeat(h0, 'b d -> b t d', t = obs.shape[1]), repeat(z, 'b d -> b t d', t = obs.shape[1])
    return cat((obs, h0, obs[..., -dim_eff:] - h0, z), dim = -1)

class BetaActor(Module):
    """Reparameterized Beta actor (mean_conc_beta) for pi_eff, pi_pot, and pi_task."""
    def __init__(self, dim_in: int, *, dim_hidden: int = 128, depth: int = 2, dim_eff: int = 0, dim_skill: int = 0, init_conc: float = 8.0):
        super().__init__()
        self.dim_eff, self.dim_skill = dim_eff, dim_skill
        self.net = NormedMLP(dim_in, *([dim_hidden] * depth), ACTION_DIM * 2, activation = SiLU())
        init.orthogonal_(self.net.layers[-1][0].weight, gain = 0.01)
        init.zeros_(self.net.layers[-1][0].bias)
        self.beta = MeanConcBeta(bounds = (-1.0, 1.0), pos_fn = 'exp', init_conc = init_conc, clamp_exp = (-1.8, 4.0), detach_entropy_mean = True)
    def params(self, x: Tensor | tuple[Tensor, ...], cond: Tensor | None = None) -> Tensor:
        obs, cond = (x[0], x[1] if len(x) == 2 else None) if isinstance(x, (list, tuple)) else (x, cond)
        feat = skill_features(obs, cond, self.dim_eff, self.dim_skill) if self.dim_skill > 0 else obs
        return rearrange(self.net(feat), '... (d p) -> ... d p', p = 2)
    def entropy(self, obs: Tensor, cond: Tensor | None = None) -> Tensor:
        return self.beta.entropy(self.params(obs, cond))
    def mean_action(self, obs: Tensor, cond: Tensor | None = None) -> Tensor:
        return self.beta.mean(self.params(obs, cond))
    def forward(self, x: Tensor | tuple[Tensor, ...]) -> Tensor:
        return (self.beta.rsample if self.training else self.beta.mean)(self.params(x))
    @torch.no_grad()
    def act(self, obs: Tensor, cond: Tensor | None = None, *, deterministic: bool = False) -> Tensor:
        return (self.beta.mean if deterministic else self.beta.rsample)(self.params(obs, cond))

class TwinCritic(Module):
    """Twin supermimic_pytorch.Critic ensemble (min(V1, V2) at eval/bootstrap)."""
    def __init__(self, dim_in: int, *, dim_hidden: int = 128, depth: int = 2, bridge: StateBridge | None = None, dim_skill: int = 0):
        super().__init__()
        self.bridge, self.dim_skill, self.dim_eff = bridge, dim_skill, (bridge.dim_eff if exists(bridge) else 0)
        self.critics = ModuleList([Critic(dim_state = dim_in, dim_goal = 0, dim_sim_context = 0, dim_hiddens = (dim_hidden,) * depth, activation = SiLU(), normed_mlp = True, state_normalizer = False) for _ in range(2)])
    def eval_from_states(self, state: Tensor, anchor_state: Tensor, skill: Tensor) -> Tensor:
        return self(state, goal = cat((self.bridge.slow_latent(anchor_state), skill), dim = -1))
    def forward(self, state: Tensor, goal = None, sim_context = None, returns: Tensor | None = None, mask: Tensor | None = None, **_) -> Tensor:
        obs = self.bridge.policy_state(state) if exists(self.bridge) else state
        feat = skill_features(obs, goal, self.dim_eff, self.dim_skill) if self.dim_skill > 0 else obs
        return 0.5 * sum(c(feat, returns = returns, mask = mask) for c in self.critics) if exists(returns) else torch.minimum(self.critics[0](feat), self.critics[1](feat))

class BinaryWinNet(Module):
    """Twin pessimistic binary win predictor p_win(s) = min(p1, p2) trained strictly via BCE on r in {0, 1}."""
    def __init__(self, dim_state: int = STATE_DIM, *, dim_hidden: int = 192, depth: int = 2, init_bias: float = -4.0):
        super().__init__()
        self.nets = ModuleList([NormedMLP(dim_state, *([dim_hidden] * depth), 1, activation = SiLU()) for _ in range(2)])
        for net in self.nets:
            init.orthogonal_(net.layers[-1][0].weight, gain = 0.01)
            init.constant_(net.layers[-1][0].bias, init_bias)
    def bce_loss(self, states: Tensor, labels: Tensor) -> Tensor:
        return 0.5 * sum(F.binary_cross_entropy_with_logits(net(states).squeeze(-1), labels) for net in self.nets)
    def prob(self, states: Tensor) -> Tensor:
        return torch.minimum(*(torch.sigmoid(net(states).squeeze(-1)) for net in self.nets))
class ContrastiveValueNet(Module):
    """Zero-geometry Contrastive RL critic f(s, g) = -||phi(s) - psi(g)||_2 over discovered win states W."""
    def __init__(self, dim_state: int = STATE_DIM, dim_goal: int = STATE_DIM, *, dim_hidden: int = 256, dim_embed: int = 64):
        super().__init__()
        self.phi = NormedMLP(dim_state, dim_hidden, dim_hidden, dim_embed, activation = SiLU())
        self.psi = NormedMLP(dim_goal, dim_hidden, dim_hidden, dim_embed, activation = SiLU())
    def value_from_zg(self, states: Tensor, win_zg: Tensor) -> Tensor:
        z_state = self.phi(states)
        dist = torch.cdist(z_state.reshape(-1, z_state.shape[-1]), win_zg)
        return (torch.logsumexp(-dist, dim = -1) - math.log(max(1, win_zg.shape[0]))).reshape(states.shape[:-1])

def load_sea_checkpoint(sea_ckpt: str, device: torch.device) -> dict:
    ck = torch.load(sea_ckpt, map_location = 'cpu', weights_only = False)
    d_lat, d_eff, d_z = int(ck['dim_latent']), int(ck['dim_eff']), int(ck['dim_skill'])
    dh, md, n_wm = int(ck.get('dim_hidden', 128)), int(ck.get('mlp_depth', 2)), int(ck.get('num_wm_members', 3))
    comp = make_compressor(torch.zeros(STATE_DIM), torch.ones(STATE_DIM), d_lat)
    comp.encoder[1] = AffineProject(torch.zeros(d_lat), torch.eye(d_eff, d_lat))
    comp.load_state_dict(ck['comp'])
    bridge = StateBridge(comp.requires_grad_(False).eval().to(device), d_eff).to(device)
    world_model = make_world_model(num_members = n_wm, dim_hidden = int(ck.get('wm_dim_hidden', 256)), depth = int(ck.get('wm_depth', 3))).to(device)
    world_model.load_state_dict(ck['world_model'])
    pot_actor, skill_actor = BetaActor(bridge.dim_policy_state, dim_hidden = dh, depth = md).to(device), BetaActor(bridge.dim_policy_state + 2 * d_eff + d_z, dim_hidden = dh, depth = md, dim_eff = d_eff, dim_skill = d_z).to(device)
    pot_critic = TwinCritic(bridge.dim_policy_state, dim_hidden = dh, depth = md, bridge = bridge).to(device)
    for mod, key in ((pot_actor, 'pot_actor'), (skill_actor, 'skill_actor'), (pot_critic, 'pot_critic')):
        mod.load_state_dict(ck[key])
        mod.requires_grad_(False).eval()
    return dict(comp = comp, bridge = bridge, world_model = world_model, pot_actor = pot_actor, skill_actor = skill_actor, pot_critic = pot_critic, dim_eff = d_eff, dim_skill = d_z, num_wm_members = n_wm)

def load_stage2_world_model(use_emp: bool, sea_ckpt: str, no_emp_ckpt: str, device: torch.device):
    if use_emp:
        b = load_sea_checkpoint(sea_ckpt, device)
        out = (b, b['world_model'], b['num_wm_members'], b['comp'], b['dim_eff'], 'With SEA Empowerment')
    else:
        ck = torch.load(no_emp_ckpt, map_location = 'cpu', weights_only = False) if Path(no_emp_ckpt).exists() else {}
        n_wm = int(ck.get('num_wm_members', 3))
        wm = make_world_model(num_members = n_wm, dim_hidden = int(ck.get('wm_dim_hidden', 256)), depth = int(ck.get('wm_depth', 3))).to(device)
        if 'world_model' in ck:
            wm.load_state_dict(ck['world_model'])
        out = (None, wm, n_wm, None, STATE_DIM, 'Without Empowerment')
    for mod in out[1].modules():
        if hasattr(mod, 'freeze') and hasattr(mod, 'frozen') and getattr(mod, '_initialized', False):
            mod.freeze()
    return out

# rollouts & value-network guided cem

@torch.no_grad()
def rollout_policy_wm(world_model: Module, state: Tensor, policy_step: Callable, horizon: int) -> tuple[Tensor, Tensor, Tensor]:
    actions, states, uncs = [], [], []
    with temp_eval(world_model):
        for step in range(horizon):
            action = policy_step(step, state)
            out = world_model(state, action)
            state, unc = out.state, getattr(out, 'epistemic_uncertainty', None)
            actions.append(action)
            states.append(state)
            uncs.append(default(unc, state.new_zeros(state.shape[0])))
    return stack(actions, dim = 1), stack(states, dim = 1), stack(uncs, dim = 1)
@torch.no_grad()
def rollout_wm(world_model: Module, state: Tensor, actions: Tensor) -> tuple[Tensor, Tensor]:
    return rollout_policy_wm(world_model, state, lambda t, _: actions[:, t], actions.shape[1])[1:]

@torch.no_grad()
def score_value_cem(states: Tensor, uncs: Tensor, *, win_net: BinaryWinNet, task_critic: Module, crl_net: ContrastiveValueNet, win_zg: Tensor, num_wins: int, discount: float = 0.97, unc_weight: float = 0.08, pot_critic: Module | None = None) -> Tensor:
    """Zero-custom-geometry Value-Network CEM score: survival WinNet + V_TD + V_CRL (+ V_pot)."""
    b, p, h, d = states.shape
    w_td, p_win = min(1.0, num_wins / 16.0), win_net.prob(states)
    v_end = task_critic(states[:, :, -1, :].reshape(b * p, d)).reshape(b, p).clamp(0.0, 1.2)
    gammas = (discount ** arange(h, **dd(states))).view(1, 1, h)
    g_task = (gammas * exclusive_cumprod(1.0 - p_win, dim = -1) * p_win).sum(dim = -1) + (discount ** h) * (1.0 - p_win).prod(dim = -1) * v_end
    v_crl = crl_net.value_from_zg(stack((states[:, :, h // 2, :], states[:, :, -1, :]), dim = 2), win_zg)
    score = (4.0 * w_td) * g_task + (1.0 - 0.72 * w_td) * 0.15 * (0.70 * v_crl[..., 1] + 0.30 * v_crl[..., 0]) - unc_weight * uncs.mean(dim = -1)
    if exists(pot_critic) and (w_emp := max(0.0, 0.70 * (1.0 - w_td))) > 0.0:
        score = score + w_emp * 0.05 * pot_critic(states[:, :, -1, :].reshape(b * p, d)).reshape(b, p)
    return score

@torch.no_grad()
def rollout_sparse_env(fp_mod, init_states: np.ndarray, action_fn: Callable, *, device: torch.device, win_cov: float = 0.85, max_steps: int = 80, step_scale: float = 40.0, seed: int = 0, return_trajs: bool = False) -> dict:
    """Vectorized binary-sparse PushT runner emitting strictly r = 1[cov >= win_cov], done = won."""
    n = len(init_states)
    env = RawPushTEnv(fp_mod, n, step_scale = step_scale, seed = seed, env_device = str(device))
    env.reset(seed = seed, reset_to_state = init_states)
    obs_seq, act_seq = torch.empty(n, max_steps + 1, STATE_DIM), torch.zeros(n, max_steps, ACTION_DIM)
    rew_seq, done_seq = torch.zeros(n, max_steps), torch.zeros(n, max_steps)
    state, cov = env.raw_state(), fp_mod.coverage(env.env.block_pose)
    obs_seq[:, 0], max_cov = state.cpu(), cov.cpu()
    trajs = [(env.env.agent_pos.cpu(), env.env.block_pose.cpu())] if return_trajs else None
    won = cov >= win_cov
    lengths = torch.where(won, 0, max_steps)
    for t in range(max_steps):
        if not (active := ~won).any():
            obs_seq[:, t + 1:] = obs_seq[:, t:t + 1]
            break
        action = einx.where('b, b d, -> b d', active, action_fn(t, state, active, obs_seq), 0.0)
        env.step(action)
        act_seq[:, t] = action.cpu()
        state, cov = env.raw_state(), fp_mod.coverage(env.env.block_pose)
        newly_won = active & (cov >= win_cov)
        rew_seq[:, t] = done_seq[:, t] = newly_won.float().cpu()
        obs_seq[:, t + 1], max_cov = state.cpu(), torch.maximum(max_cov, cov.cpu())
        if exists(trajs):
            trajs.append((env.env.agent_pos.cpu(), env.env.block_pose.cpu()))
        lengths[newly_won], won = t + 1, won | newly_won
    lens_cpu = lengths.cpu()
    final_xy = (obs_seq[arange(n), lens_cpu.clamp(max = max_steps), 2:4] + 1.0) * 256.0
    out = dict(env_steps = int(lens_cpu.clamp(min = 1).sum().item()), obs_seq = obs_seq, act_seq = act_seq, rew_seq = rew_seq, done_seq = done_seq, lengths = lens_cpu, max_cov = max_cov, won = won.cpu(), fin_dist = (final_xy - tensor(GOAL_COM, dtype = torch.float32)).norm(dim = -1))
    if exists(trajs):
        ap, bp = zip(*trajs)
        out.update(agent_pos = stack(ap, dim = 1), block_pose = stack(bp, dim = 1))
    return out

def make_explore_policy(n: int, *, sea_bundle: dict | None, device: torch.device, pot_k: int = 8, skill_k: int = 24, scale_range: tuple[float, float] = (0.25, 1.0), seed: int = 0):
    gen, period, (lo, hi) = torch.Generator(device = device).manual_seed(seed + 17), max(1, pot_k + skill_k), scale_range
    scale = torch.empty(n, 1, device = device).uniform_(lo, hi, generator = gen)
    rand_act = torch.empty(n, ACTION_DIM, device = device).uniform_(-1.0, 1.0, generator = gen)
    skill_z = l2norm(torch.randn(n, sea_bundle['dim_skill'], device = device, generator = gen)) if exists(sea_bundle) else None
    anchor_h0 = None
    @torch.no_grad()
    def act_fn(t: int, state: Tensor | None = None, _active = None, _obs = None) -> Tensor:
        nonlocal skill_z, anchor_h0
        if exists(sea_bundle):
            br, phase = sea_bundle['bridge'], t % period
            if phase < pot_k:
                return sea_bundle['pot_actor'].act(br.policy_state(state), deterministic = False)
            if phase == pot_k or not exists(anchor_h0):
                skill_z, anchor_h0 = l2norm(torch.randn(n, sea_bundle['dim_skill'], device = device, generator = gen)), br.slow_latent(state)
                scale.uniform_(lo, hi, generator = gen)
            return sea_bundle['skill_actor'].act(br.policy_state(state), cat((anchor_h0, skill_z), dim = -1), deterministic = False) * scale
        if t % 4 == 0:
            rand_act.uniform_(-1.0, 1.0, generator = gen)
        if t % period == 0:
            scale.uniform_(lo, hi, generator = gen)
        return rand_act * scale
    return act_fn

def make_reactive_policy(task_actor: BetaActor, n: int, *, deterministic: bool = True, det_frac: float = 0.0, device: torch.device):
    det_mask = arange(n, device = device) < int(round(n * det_frac))
    @torch.no_grad()
    def act_fn(_t: int, state: Tensor, _active = None, _obs = None) -> Tensor:
        with temp_eval(task_actor):
            if deterministic:
                return task_actor.act(state, deterministic = True)
            stoch = task_actor.act(state, deterministic = False)
            return einx.where('b, b d, b d -> b d', det_mask, task_actor.act(state, deterministic = True), stoch) if det_mask.any() else stoch
    return act_fn

def make_value_cem_policy(
    n: int, world_model: Module, win_net: BinaryWinNet, task_critic: Module, crl_net: ContrastiveValueNet, win_zg: Tensor, num_wins: int,
    *, task_actor: BetaActor | None, sea_bundle: dict | None, device: torch.device, horizon: int = 10, pop: int = 128, gens: int = 3,
    commit_k: int = 2, action_noise: float = 0.0, explore_stuck: bool = False, discount: float = 0.97, unc_weight: float = 0.08, seed: int = 0
):
    gen, num_elites = torch.Generator(device = device).manual_seed(seed + 11), max(2, int(pop * 0.10))
    pot_critic = sea_bundle['pot_critic'] if exists(sea_bundle) else None
    stuck_rem = torch.zeros(n, dtype = torch.long, device = device)
    stuck_explore = make_explore_policy(n, sea_bundle = sea_bundle, device = device, pot_k = 0, skill_k = 6, seed = seed + 31) if explore_stuck else None
    warm_mean, chosen = None, None
    score = lambda s, u: score_value_cem(s, u, win_net = win_net, task_critic = task_critic, crl_net = crl_net, win_zg = win_zg, num_wins = num_wins, discount = discount, unc_weight = unc_weight, pot_critic = pot_critic)
    @torch.no_grad()
    def act_fn(t: int, state: Tensor, active: Tensor, obs_seq: Tensor) -> Tensor:
        nonlocal warm_mean, chosen, stuck_rem
        j = t % commit_k
        if j == 0:
            with temp_eval(world_model), temp_eval(win_net), temp_eval(task_critic), temp_eval(crl_net):
                pi_acts, pi_score, sea_acts = None, None, None
                if exists(task_actor):
                    with temp_eval(task_actor):
                        pi_acts, pi_s, pi_u = rollout_policy_wm(world_model, state, lambda _, s: task_actor.act(s, deterministic = True), horizon)
                    pi_score = score(pi_s[:, None], pi_u[:, None])[:, 0]
                n_sea = min(8, pop // 8) if (exists(sea_bundle) and num_wins < 32) else 0
                if n_sea > 0:
                    sea_fn = make_explore_policy(n * n_sea, sea_bundle = sea_bundle, device = device, pot_k = min(4, horizon // 2), skill_k = horizon, scale_range = (1.0, 1.0), seed = seed + t)
                    sea_acts = rearrange(rollout_policy_wm(world_model, repeat(state, 'b d -> (b k) d', k = n_sea), lambda step, s: sea_fn(step, s), horizon)[0], '(b k) h a -> b k h a', b = n)
                mean = init_mean.clone() if exists(init_mean := default(warm_mean, pi_acts)) else torch.zeros((n, horizon, ACTION_DIM), device = device)
                std, s0_rep = torch.full_like(mean, 0.70), repeat(state, 'b d -> (b p) d', p = pop)
                for g in range(gens):
                    acts = (mean[:, None] + std[:, None] * torch.randn((n, pop, horizon, ACTION_DIM), device = device, generator = gen)).clamp(-1.0, 1.0)
                    offset = 0
                    if g == 0 and exists(pi_acts):
                        n_pi = pop // 4
                        pi_noise = torch.randn((n, n_pi, horizon, ACTION_DIM), device = device, generator = gen) * 0.18
                        pi_noise[:, 0] = 0.0
                        acts[:, :n_pi], offset = (pi_acts[:, None] + pi_noise).clamp(-1.0, 1.0), n_pi
                    if g == 0 and exists(sea_acts):
                        acts[:, offset:offset + n_sea] = sea_acts
                    pred_s, pred_u = rollout_wm(world_model, s0_rep, rearrange(acts, 'b p h a -> (b p) h a'))
                    scores = score(rearrange(pred_s, '(b p) h d -> b p h d', b = n), rearrange(pred_u, '(b p) h -> b p h', b = n))
                    elites = batched_index_select(acts, scores.topk(num_elites, dim = 1).indices, dim = 1)
                    mean, std = elites.mean(dim = 1), elites.std(dim = 1).clamp(min = 0.05)
                chosen = mean
                if exists(pi_acts):
                    mean_s, mean_u = rollout_wm(world_model, state, chosen)
                    chosen = einx.where('b, b h a, b h a -> b h a', pi_score > score(mean_s[:, None], mean_u[:, None])[:, 0], pi_acts, chosen)
                warm_mean = CEMPlanner.shift_warm_start(chosen, commit_k = commit_k)
        action = chosen[:, j]
        if action_noise > 0.0:
            action = (action + action_noise * torch.randn((n, ACTION_DIM), device = device, generator = gen)).clamp(-1.0, 1.0)
        if exists(stuck_explore):
            if t >= 6 and (stag := active & (stuck_rem == 0) & ((state - obs_seq[:, t - 6].to(device)).norm(dim = -1) < 0.035)).any():
                stuck_rem[stag] = 6
            if (in_burst := active & (stuck_rem > 0)).any():
                action = einx.where('b, b d, b d -> b d', in_burst, stuck_explore(t, state), action)
                stuck_rem = (stuck_rem - in_burst.long()).clamp(min = 0)
        return action
    return act_fn

@torch.no_grad()
def collect_random_rollouts(env: RawPushTEnv, num_episodes: int, ep_len: int, *, device: torch.device, seed: int = 0) -> tuple[Tensor, Tensor]:
    obs_list, act_list, n = [], [], env.num_envs
    for got in range(0, num_episodes, n):
        env.reset(seed = seed + got)
        policy = make_explore_policy(n, sea_bundle = None, device = device, pot_k = 0, skill_k = 24, seed = seed + got)
        obs, act = env.rollout(ep_len, lambda t, _: policy(t))
        obs_list.append(obs[:min(n, num_episodes - got)])
        act_list.append(act[:min(n, num_episodes - got)])
    return cat(obs_list), cat(act_list)

@torch.no_grad()
def collect_switched_rollouts(env: RawPushTEnv, bridge: StateBridge, pot_actor: BetaActor, skill_actor: BetaActor, dim_skill: int, device: torch.device, *, skill_len: int = 50, max_switch_steps: int = 20, use_potential: bool = False):
    n = env.num_envs
    env.reset()
    switch_t = einx.where('b, , b -> b', torch.rand(n) < 0.30, 0, torch.randint(1, max_switch_steps + 1, (n,))) if use_potential else torch.zeros(n, dtype = torch.long)
    skills, h0 = sample_skills(n, dim_skill, device = device), bridge.slow_latent(env.raw_state().to(device))
    def step_fn(t: int, s: Tensor) -> Tensor:
        s_dev, p_dev = s.to(device), bridge.policy_state(s.to(device))
        if (at_sw := switch_t == t).any():
            h0[at_sw.to(device)] = bridge.slow_latent(s_dev[at_sw.to(device)])
        a_sk = skill_actor.act(p_dev, cat((h0, skills), dim = -1), deterministic = False)
        return einx.where('b, b d, b d -> b d', (t < switch_t).to(device), pot_actor.act(p_dev, deterministic = False), a_sk) if (t < switch_t).any() else a_sk
    with temp_eval(pot_actor), temp_eval(skill_actor):
        all_s, all_a = env.rollout(int(switch_t.max().item()) + skill_len, step_fn)
    row_idx = arange(n)[:, None]
    return all_s[row_idx, switch_t[:, None] + arange(skill_len + 1)], all_a[row_idx, switch_t[:, None] + arange(skill_len)], skills.cpu(), all_s, all_a

# evaluation, plots & video rendering

@torch.no_grad()
def eval_wm_h10(world_model: Module, test_push: dict, device: torch.device) -> dict:
    pred, true = rollout_wm(world_model, test_push['obs'][:, 0].to(device), test_push['act'].to(device))[0].cpu(), test_push['obs'][:, 1:]
    th_p, th_t = torch.atan2(pred[:, 9, 5], pred[:, 9, 4]), torch.atan2(true[:, 9, 5], true[:, 9, 4])
    return dict(h10_blk_px = round(float((pred[:, 9, 2:4] - true[:, 9, 2:4]).norm(dim = -1).mean() * 256.0), 1), h10_rot_deg = round(float(torch.atan2((th_p - th_t).sin(), (th_p - th_t).cos()).abs().mean() * 180.0 / math.pi), 1))
def summarize_sparse(res: dict) -> dict:
    mc = res['max_cov']
    return dict(sr_pct = round(float(res['won'].float().mean() * 100.0), 1), ge90_pct = round(float((mc >= 0.90).float().mean() * 100.0), 1), win95_pct = round(float((mc > 0.95).float().mean() * 100.0), 1), mean_cov = round(float(mc.mean()), 3), fin_dist = round(float(res['fin_dist'].mean()), 1))

@torch.no_grad()
def evaluate_sea(fp_mod, bridge: StateBridge, clf: SkillClassifier, pot_actor: BetaActor, skill_actor: BetaActor, *, dim_skill: int, device: torch.device, pot_steps: int = 20, skill_len: int = 50, discount: float = 0.96, num_skills: int = 16) -> dict:
    skills = l2norm(cat((torch.eye(dim_skill), -torch.eye(dim_skill), torch.randn(num_skills, dim_skill, generator = torch.Generator().manual_seed(12345))))[:num_skills]).to(device)
    env, h0 = RawPushTEnv(fp_mod, num_skills), None
    env.reset(reset_to_state = np.tile(np.array([96.0, 110.0, 256.0, 211.0, 0.0], np.float32), (num_skills, 1)))
    def step_fn(t: int, s: Tensor) -> Tensor:
        nonlocal h0
        s_dev = s.to(device)
        if t == pot_steps:
            h0 = bridge.slow_latent(s_dev)
        p_dev = bridge.policy_state(s_dev)
        return pot_actor.act(p_dev, deterministic = True) if t < pot_steps else skill_actor.act(p_dev, cat((h0, skills), dim = -1), deterministic = True)
    with temp_eval(clf), temp_eval(pot_actor), temp_eval(skill_actor):
        obs, _ = env.rollout(pot_steps + skill_len, step_fn)
        disp = ((obs[:, -1, 2:4] - obs[:, pot_steps, 2:4]) * 256.0).norm(dim = -1)
        ft = pot_steps + sample_truncated_geometric(torch.full((num_skills,), skill_len, dtype = torch.long), discount)
        mi = float(clf.reward(bridge.policy_state(obs[:, pot_steps].to(device)), bridge.policy_state(obs[arange(num_skills), ft].to(device)), skills, partition_weight = 1.0, increment_step = False).mean().item())
    return dict(touch = float((disp > 5.0).float().mean()), disp = float(disp.mean()), mi = mi)

def render_rollout_grid(fp_mod, trajs: dict, indices: list[int], out_prefix: Path, *, cell: int = 188, fps: int = 12):
    cols, T = min(4, len(indices)), trajs['agent_pos'].shape[1]
    rows = max(1, len(indices) // cols)
    idx = indices[:rows * cols]
    frames = fp_mod.render(trajs['agent_pos'][idx].cpu().reshape(-1, 2), trajs['block_pose'][idx].cpu().reshape(-1, 3), cell, cell, antialias = 2)
    grid = rearrange(F.pad(frames, (0, 0, 2, 2, 2, 2), value = 24).numpy(), '(r c t) h w ch -> t (r h) (c w) ch', r = rows, c = cols, t = T)
    seq = list(grid[::(stride := 2 if T > 45 else 1)]) + ([grid[-1]] if (T - 1) % stride else []) + [grid[-1]] * 8
    imageio.imwrite(str(out_prefix.with_name(out_prefix.name + '_final.png')), seq[-1])
    imageio.mimsave(str(out_prefix.with_suffix('.gif')), seq, fps = fps, loop = 0)
    imageio.mimsave(str(out_prefix.with_suffix('.mp4')), seq, fps = fps, codec = 'libx264', quality = 8)

def plot_sparse_curves(emp_rows: list[dict], out_png: Path, *, no_emp_rows: list[dict] | None = None, win_cov: float = 0.85, target_sr: float = 95.0):
    fig, axes = plt.subplots(1, 3, figsize = (15.0, 4.6), dpi = 150)
    arms = [(emp_rows, '-', '#2563eb', '#059669', 'With SEA Empowerment')] + ([(no_emp_rows, '--', '#dc2626', '#9ca3af', 'Without Empowerment')] if exists(no_emp_rows) else [])
    for rows, ls, c1, c2, lbl in arms:
        xs = [r['env_steps'] / 1000.0 for r in rows]
        axes[0].plot(xs, [r['cem_sr_pct'] for r in rows], ls + 'D', color = c1, lw = 2.4, ms = 4.5, label = f'{lbl}: Value-Net CEM')
        axes[0].plot(xs, [r['pi_sr_pct'] for r in rows], ls + 'o', color = c2, lw = 2.0, ms = 4.0, label = f'{lbl}: Reactive pi_task')
        axes[1].plot(xs, [r['total_wins'] for r in rows], ls + 's', color = c1, lw = 2.4, ms = 4.5, label = lbl)
        axes[2].plot(xs, [r['h10_blk_px'] for r in rows], ls + 'o', color = c1, lw = 2.3, ms = 4.0, label = lbl)
    axes[0].axhline(target_sr, color = '#16a34a', ls = ':', lw = 1.4, label = f'{target_sr:.0f}% Target')
    max_err = max(50.0, max(r['h10_blk_px'] for rows, *_ in arms for r in rows) * 1.2)
    for ax, (title, ylabel, ylim) in zip(axes, [(f'Binary Sparse SR (cov >= {win_cov:.2f})', 'Success Rate (%)', (-2, 105)), ('Cumulative Binary Wins (r = 1)', 'Winning Episodes', None), ('WM 10-Step Contact Error', 'Block Error (px)', (0, max_err))]):
        ax.set(title = title, ylabel = ylabel, xlabel = 'Task Environment Steps (k)', **({} if ylim is None else dict(ylim = ylim)))
        ax.grid(True, alpha = 0.28)
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(fontsize = 7.8)
    fig.suptitle('Pure Binary Sparse PushT (Zero Custom Geometry) — SuperMimic WM + Critic + Policy', fontsize = 11.5, fontweight = 'bold')
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)

# stage 1 - unsupervised sea empowerment with supermimic

def train(
    x_jepa_dir: str = '../x-jepa', out_dir: str = 'runs/sea_pusht_supermimic_state', device: str = 'auto', rounds: int = 120, num_envs: int = 64,
    skill_len: int = 50, max_switch_steps: int = 20, comp_warmup_rounds: int = 12, comp_steps: int = 1200, warmup_wm_updates: int = 300,
    wm_updates: int = 16, policy_updates: int = 10, critic_updates: int = 14, pot_start_round: int = 12, batch_size: int = 256, eval_every: int = 10, seed: int = 42
):
    """Stage 1: Unsupervised SEA empowerment on Faster PushT using shared SuperMimic WorldModelEnsemble."""
    dev, fp_mod, out_path = setup_run(x_jepa_dir, out_dir, device, seed)
    discount, pot_discount = 0.96, 0.95
    wm_h, imag_h, pot_imag_h, crit_h = min(10, skill_len), min(20, skill_len), min(16, skill_len), min(24, skill_len)
    env = RawPushTEnv(fp_mod, num_envs, seed = seed)
    comp, dim_eff, warm_obs, warm_act = fit_state_compressor(env, dev, skill_len = skill_len, warmup_rounds = comp_warmup_rounds, steps = comp_steps)
    dim_skill, bridge = dim_eff, StateBridge(comp, dim_eff).to(dev)
    clf = SkillClassifier(ReZeroMLP(dim_eff, 64, dim_skill, depth = 1, orthogonal_skip_gain = 0.5), total_steps = rounds, anneal_fracs = (0.30, 0.75), temperature = 0.10, noise_std = 0.05, num_samples = 512, sigreg_weight = 0.03, sigreg_scale = 0.20, extract_obs = lambda s: s[..., -dim_eff:]).to(dev)
    clf_opt, world_model = Adam(clf.parameters(), lr = 3e-4), make_world_model().to(dev)
    wm_trainer = WorldModelTrainer(world_model, lr = 1e-3, weight_decay = 1e-3, max_grad_norm = 1.0, lr_end = 2.5e-4, total_steps = warmup_wm_updates + rounds * wm_updates)
    dim_sk_in = bridge.dim_policy_state + 2 * dim_eff + dim_skill
    skill_actor, pot_actor = BetaActor(dim_sk_in, dim_eff = dim_eff, dim_skill = dim_skill).to(dev), BetaActor(bridge.dim_policy_state).to(dev)
    skill_critic, pot_critic = TwinCritic(dim_sk_in, bridge = bridge, dim_skill = dim_skill).to(dev), TwinCritic(bridge.dim_policy_state, bridge = bridge).to(dev)

    def skill_rew(next_s: Tensor, refs, **_) -> Tensor:
        with frozen(clf, eval = True):
            emb = clf.encode_state(bridge.policy_state(next_s))
            return effective_reward(repeat(refs['anchor_embed'], 'b d -> (b t) d', t = next_s.shape[1]), rearrange(emb, 'b t d -> (b t) d'), repeat(refs['skill'], 'b d -> (b t) d', t = next_s.shape[1]), temperature = clf.temperature, num_samples = 256, partition_weight = clf.partition_weight).reshape(next_s.shape[:2])
    to_pol = lambda s, _: bridge.policy_state(s)
    skill_sm = make_supermimic(skill_actor, world_model, skill_critic, dev, state_to_obs = to_pol, reward_fn = skill_rew, discount_factor = discount, epistemic_penalty_weight = 0.5)
    def pot_rew(next_s: Tensor, _refs, **_) -> Tensor:
        with frozen(skill_sm.target_critic, eval = True):
            return estimate_empowerment(next_s.reshape(-1, STATE_DIM), skill_sm.target_critic.eval_from_states, dim_skill, num_skills = 8, discount = discount, clamp_min = None).reshape(next_s.shape[:2])
    pot_sm = make_supermimic(pot_actor, world_model, pot_critic, dev, state_to_obs = to_pol, reward_fn = pot_rew, discount_factor = pot_discount, epistemic_penalty_weight = 0.25)
    sk_a_opt, pt_a_opt = AdamW(skill_actor.parameters(), lr = 7e-4, betas = (0.9, 0.95), weight_decay = 1e-5), AdamW(pot_actor.parameters(), lr = 7e-4, betas = (0.9, 0.95), weight_decay = 1e-5)
    sk_a_sch, pt_a_sch = CosineAnnealingLR(sk_a_opt, T_max = max(1, rounds * policy_updates), eta_min = 1e-4), CosineAnnealingLR(pt_a_opt, T_max = max(1, max(1, rounds - pot_start_round + 1) * 4), eta_min = 1e-4)
    sk_c_opt, pt_c_opt = AdamW(trainable_parameters(skill_critic), lr = 1e-3, weight_decay = 1e-5), AdamW(trainable_parameters(pot_critic), lr = 1e-3, weight_decay = 1e-5)
    max_pot_t = max(warm_act.shape[1], max_switch_steps + skill_len)
    skill_buf = make_buffer(out_path / 'replay_skill', 4096, skill_len, WM_FIELDS, dict(anchor = ('float', STATE_DIM), skill = ('float', dim_skill)))
    pot_buf = make_buffer(out_path / 'replay_pot', 2800, max_pot_t, WM_FIELDS)
    def slow_deltas(states: Tensor) -> Tensor:
        h = comp.encode_detached(states.to(dev)).cpu()
        return (h[:, 1:] - h[:, :-1]).norm(dim = -1)
    wdh = slow_deltas(warm_obs)
    dh_thresh = max(0.012, min(0.04, max(3.5 * float(wdh.median()), 0.7 * float(torch.quantile(wdh.reshape(-1), 0.94)))))
    to_moved = lambda dh: dict(contacts = (dh > dh_thresh).float().unsqueeze(-1), has_moved = dh > dh_thresh)
    store_episodes(pot_buf, warm_obs, warm_act, step_fields = to_moved(wdh))
    def collect_round(use_pot: bool, sw_steps: int = max_switch_steps) -> int:
        sk_s, sk_a, z, all_s, all_a = collect_switched_rollouts(env, bridge, pot_actor, skill_actor, dim_skill, dev, skill_len = skill_len, max_switch_steps = sw_steps, use_potential = use_pot)
        store_episodes(skill_buf, sk_s, sk_a, step_fields = to_moved(slow_deltas(sk_s)), meta = dict(anchor = sk_s[:, 0], skill = z))
        store_episodes(pot_buf, all_s, all_a, step_fields = to_moved(slow_deltas(all_s)))
        return all_a.shape[0] * all_a.shape[1]
    for _ in range(4):
        collect_round(use_pot = False, sw_steps = 0)
    recent_wm = 384 * max_pot_t
    wm_mix = [(0.40, dict(filter_fields = dict(has_moved = True), window_filter_mode = 'any')), (0.35, dict(max_age = recent_wm)), (0.25, dict())]
    sk_mix, pot_mix = [(0.65, dict(max_age = 384 * skill_len)), (0.35, dict())], [(0.60, dict(max_age = recent_wm)), (0.40, dict())]
    fresh_mix = [(0.50, dict(filter_fields = dict(has_moved = True))), (0.50, dict(max_age = recent_wm))]
    fit_wm(wm_trainer, pot_buf, warmup_wm_updates, batch_size = batch_size, horizon = wm_h, mixture = wm_mix, device = dev)
    def relabel_her(batch, her_prob: float) -> Tensor:
        if her_prob <= 0.0:
            return batch.skill
        with torch.no_grad():
            ep_idx, t_idx = batch.indices[:, 0].cpu(), batch.indices[:, 1].cpu()
            rem = skill_len - t_idx
            t_fut = einx.where('b, , b -> b', torch.rand(len(ep_idx)) < 0.5, skill_len - 1, t_idx + (torch.rand(len(ep_idx)) * rem.float()).long().clamp(max = rem - 1))
            s_fut = torch.from_numpy(skill_buf.data['next_state'][ep_idx.numpy(), t_fut.numpy()].copy()).to(dev)
            dh = clf.encode_state(bridge.policy_state(s_fut)) - clf.encode_state(bridge.policy_state(batch.anchor))
            mask = (torch.rand(len(ep_idx), device = dev) < her_prob) & (dh.norm(dim = -1) > clf.temperature)
            return einx.where('b, b d, b d -> b d', mask, l2norm(dh), batch.skill) if mask.any() else batch.skill
    def imag_update(sm: SuperMimic, actor: BetaActor, a_opt, a_sch, critic: TwinCritic, c_opt, s0: Tensor, *, h: int, ent_w: float, cond: Tensor | None = None, refs: dict | None = None):
        roll = sm(s0, actor_cond = cond, references = refs, num_rollout_timesteps = h)
        a_loss = sm.actor_loss(roll.rewards, final_state = roll.states[:, -1], final_goal = cond, uncertainties = roll.uncertainties, actions = roll.actions) - ent_w * actor.entropy(bridge.policy_state(roll.states[:, :-1].detach()), cond).mean()
        step_opt(a_opt, a_loss, actor.parameters(), sch = a_sch)
        imag_r = roll.rewards.detach() - (sm.epistemic_penalty_weight * roll.uncertainties.detach() if exists(roll.uncertainties) else 0.0)
        update_critic(sm, critic, c_opt, roll.states, imag_r, goals = cond)

    t0, env_steps, history, test_push = time.perf_counter(), 0, [], build_heldout_push_tasks(fp_mod, seed = 999)
    for rnd in range(1, rounds + 1):
        env_steps += collect_round(use_pot = rnd > pot_start_round)
        clf.set_step_(rnd)
        fit_wm(wm_trainer, pot_buf, wm_updates, batch_size = batch_size, horizon = wm_h, mixture = wm_mix, device = dev)

        # skill classifier
        clf.train()
        for _ in range(10):
            cb = sample_buf(skill_buf, batch_size, dev, horizon = skill_len, max_age = 512 * skill_len, replacement = min(skill_buf.num_episodes, 512) < batch_size, fields = ('next_state',), to_named_tuple = ('anchor', 'next_state', 'skill'))
            ft = sample_truncated_geometric(torch.full((batch_size,), skill_len, dtype = torch.long, device = dev), discount) - 1
            step_opt(clf_opt, clf(bridge.policy_state(cb.anchor), bridge.policy_state(cb.next_state[arange(batch_size, device = dev), ft]), cb.skill), clf.parameters(), clip = 10.0)

        # skill critic & actor
        her_prob = 0.50 * (1.0 - (rnd - 1) / max(1, rounds - 1))
        skill_critic.train()
        for _ in range(critic_updates):
            rb = sample_buf(skill_buf, batch_size, dev, horizon = crit_h, mixture = sk_mix, fields = ('state', 'next_state'), return_indices = True)
            zb = relabel_her(rb, her_prob)
            with torch.no_grad():
                pa, pn = bridge.policy_state(rb.anchor), bridge.policy_state(rb.next_state)
                rews = clf.reward(pa[:, None].expand_as(pn), pn, zb[:, None].expand(batch_size, crit_h, dim_skill), increment_step = False)
                goals = cat((bridge.slow_latent(rb.anchor), zb), dim = -1)
            update_critic(skill_sm, skill_critic, sk_c_opt, cat((rb.state, rb.next_state[:, -1:]), dim = 1), rews, goals = goals)
        ent_coef = 0.0025 + 0.0095 * 0.5 * (1.0 + math.cos(math.pi * (rnd - 1) / max(1, rounds - 1)))
        skill_actor.train()
        for _ in range(policy_updates):
            mb = sample_buf(skill_buf, batch_size // 2, dev, timestep_level = True, mixture = sk_mix, fields = ('state',), return_indices = True)
            fb = sample_buf(pot_buf, batch_size - batch_size // 2, dev, timestep_level = True, mixture = fresh_mix, fields = ('state',))
            s_in, s_anc = cat((mb.state, fb.state)), cat((mb.anchor, fb.state))
            z_im = cat((relabel_her(mb, her_prob), sample_skills(fb.state.shape[0], dim_skill, device = dev)))
            with torch.no_grad(), temp_eval(clf):
                cond, anc_emb = cat((bridge.slow_latent(s_anc), z_im), dim = -1), clf.encode_state(bridge.policy_state(s_anc))
            imag_update(skill_sm, skill_actor, sk_a_opt, sk_a_sch, skill_critic, sk_c_opt, s_in, h = imag_h, ent_w = ent_coef, cond = cond, refs = dict(anchor_embed = anc_emb, skill = z_im))

        # potential empowerment critic & actor
        if rnd >= pot_start_round:
            pot_critic.train()
            for _ in range(8):
                pb = sample_buf(pot_buf, batch_size, dev, horizon = crit_h, mixture = pot_mix, fields = ('state', 'next_state'))
                with torch.no_grad(), temp_eval(skill_sm.target_critic):
                    emp_r = estimate_empowerment(pb.next_state.reshape(-1, STATE_DIM), skill_sm.target_critic.eval_from_states, dim_skill, num_skills = 8, discount = discount, clamp_min = None).reshape(batch_size, crit_h)
                update_critic(pot_sm, pot_critic, pt_c_opt, cat((pb.state, pb.next_state[:, -1:]), dim = 1), emp_r)
            pot_actor.train()
            for _ in range(4):
                imag_update(pot_sm, pot_actor, pt_a_opt, pt_a_sch, pot_critic, pt_c_opt, sample_buf(pot_buf, batch_size, dev, timestep_level = True, mixture = pot_mix, fields = ('state',)).state, h = pot_imag_h, ent_w = 0.004)

        if rnd == 1 or rnd % eval_every == 0 or rnd == rounds:
            ev, h10 = evaluate_sea(fp_mod, bridge, clf, pot_actor, skill_actor, dim_skill = dim_skill, device = dev, pot_steps = max_switch_steps, skill_len = skill_len, discount = discount), eval_wm_h10(world_model, test_push, dev)
            history.append(dict(round = rnd, env_steps = env_steps, **h10, **ev))
            print(f'rnd={rnd:3d} | steps={env_steps:7d} | H10={h10["h10_blk_px"]:4.1f}px | tch={ev["touch"]*100:5.1f}% | disp={ev["disp"]:5.1f}px | MI={ev["mi"]:.2f}', flush = True)

    torch.save(dict(input_mode = 'state', dim_latent = 8, dim_eff = dim_eff, dim_skill = dim_skill, num_wm_members = 3, wm_dim_hidden = 256, wm_depth = 3, dim_hidden = 128, mlp_depth = 2, comp = comp.state_dict(), classifier = clf.state_dict(), world_model = world_model.state_dict(), skill_actor = skill_actor.state_dict(), skill_critic = skill_critic.state_dict(), pot_actor = pot_actor.state_dict(), pot_critic = pot_critic.state_dict(), history = history), out_path / 'checkpoint.pt')
    print(f'Saved Stage-1 SEA checkpoint to {out_path / "checkpoint.pt"} ({env_steps:,} steps in {time.perf_counter() - t0:.1f}s)', flush = True)
    return history

# stage 2 - without-empowerment baseline & binary-sparse solver

class SparseMemory:
    """Ring buffer for Contrastive RL pairs plus discovered binary-win episode/state pools."""
    def __init__(self, cap: int, max_len: int, dim_goal: int, goal_feat_fn: Callable[[Tensor], Tensor], device: torch.device):
        self.cap, self.max_len, self.goal_feat, self.device = cap, max_len, goal_feat_fn, device
        self.states, self.goals = torch.zeros(cap, max_len + 1, STATE_DIM, device = device), torch.zeros(cap, max_len + 1, dim_goal, device = device)
        self.lengths, self.ptr, self.size, self.total_wins = torch.zeros(cap, dtype = torch.long, device = device), 0, 0, 0
        self.win_eps, self.win_states, self.hard_negs = deque(maxlen = 1500), deque(maxlen = 1500), deque(maxlen = 1500)

    def ingest(self, res: dict, task_buf: ReplayBuffer, ret_buf: ReplayBuffer, *, to_ret: bool = False):
        obs, act, rew, done, lengths, won = (res[k] for k in ('obs_seq', 'act_seq', 'rew_seq', 'done_seq', 'lengths', 'won'))
        with torch.no_grad():
            g_all = self.goal_feat(obs.to(self.device))
        ret_added = 0
        for i in range(len(obs)):
            if (L := int(lengths[i])) < 2:
                continue
            is_win, s_i, a_i, r_i, d_i, g_i = bool(won[i]), obs[i, :L + 1], act[i, :L], rew[i, :L], done[i, :L], g_all[i, :L + 1]
            moved = (g_i[1:] - g_i[:-1]).norm(dim = -1).cpu() > 0.02
            for _ in range((2 if is_win else 1) if L >= 4 else 0):
                Lc = min(L, self.max_len)
                self.states[self.ptr, :Lc + 1], self.goals[self.ptr, :Lc + 1], self.lengths[self.ptr] = s_i[:Lc + 1].to(self.device), g_i[:Lc + 1], Lc
                self.ptr, self.size = (self.ptr + 1) % self.cap, min(self.cap, self.size + 1)
            sf = dict(reward = r_i[None], done = d_i[None], contacts = moved.float()[None, :, None], has_moved = moved[None])
            store_episodes(task_buf, s_i[None], a_i[None], step_fields = sf)
            if to_ret and not is_win and ret_buf.num_episodes < 512 and ret_added < 64:
                ret_added += 1
                store_episodes(ret_buf, s_i[None], a_i[None], step_fields = sf)
            if is_win:
                self.total_wins += 1
                self.win_eps.append((s_i.clone(), a_i.clone(), r_i.clone(), d_i.clone()))
                self.win_states.append(s_i[-1].clone())
                self.hard_negs.append(s_i[max(0, L - 12):L].clone())
    def sample_crl_pairs(self, batch_size: int = 512) -> tuple[Tensor, Tensor]:
        ep = torch.randint(0, self.size, (cand := batch_size * 3,), device = self.device)
        ts = (torch.rand(cand, device = self.device) * ((Ls := self.lengths[ep]) - 2).clamp(min = 1).float()).long()
        rem = (Ls - ts).clamp(min = 1)
        dt = torch.where(torch.rand(cand, device = self.device) < 0.35, torch.randint(1, 7, (cand,), device = self.device).clamp(max = rem), sample_truncated_geometric(rem, 0.95))
        s_cur, g_fut = self.states[ep, ts], self.goals[ep, ts + dt]
        dg = (g_fut - self.goals[ep, ts]).norm(dim = -1)
        mov = (dg > dg.median().clamp(min = 1e-4)).nonzero().squeeze(-1)
        k_mov = int(batch_size * 0.65)
        idx = cat((mov[:k_mov], arange(batch_size - k_mov, device = self.device))) if mov.numel() >= k_mov else arange(batch_size, device = self.device)
        return s_cur[idx], g_fut[idx]
    def sample_win_windows(self, n: int, h: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        ws, wr, wd, mask = torch.zeros(n, h + 1, STATE_DIM), torch.zeros(n, h), torch.ones(n, h), torch.zeros(n, h)
        for i in range(n):
            s, _, r, d = self.win_eps[int(np.random.randint(len(self.win_eps)))]
            L, k = len(r), min(len(r), h)
            st = 0 if L <= h else ((L - h) if np.random.rand() < 0.75 else int(np.random.randint(L - h + 1)))
            ws[i, :k + 1], wr[i, :k], wd[i, :k], mask[i, :k] = s[st:st + k + 1], r[st:st + k], d[st:st + k], 1.0
            ws[i, k + 1:] = s[-1:]
        return tuple(t.to(self.device) for t in (ws, wr, wd, mask))

def pretrain_no_emp(x_jepa_dir: str = '../x-jepa', out_dir: str = 'runs/no_emp_pretrain_state', device: str = 'auto', target_env_steps: int = 522_240, wm_updates: int = 2220, batch_size: int = 256, seed: int = 42):
    """Matched Without-Empowerment Stage-1 pretraining using smooth random actions."""
    dev, fp_mod, out_path = setup_run(x_jepa_dir, out_dir, device, seed)
    ep_len, n_eps = 64, math.ceil(target_env_steps / 64)
    all_obs, all_act = collect_random_rollouts(RawPushTEnv(fp_mod, min(1024, n_eps), seed = seed, env_device = str(dev)), n_eps, ep_len, device = dev, seed = seed)
    moved = (ds := (all_obs[:, 1:] - all_obs[:, :-1]).norm(dim = -1)) > float(torch.quantile(ds.reshape(-1), 0.85))
    with tempfile.TemporaryDirectory(prefix = 'no_emp_wm_') as tmp:
        buf = make_buffer(Path(tmp) / 'buf', all_obs.shape[0], ep_len, WM_FIELDS)
        store_episodes(buf, all_obs, all_act, step_fields = dict(contacts = moved.float().unsqueeze(-1), has_moved = moved))
        wm = make_world_model().to(dev)
        fit_wm(WorldModelTrainer(wm, lr = 1e-3, weight_decay = 1e-3, max_grad_norm = 1.0, lr_end = 2.5e-4, total_steps = wm_updates), buf, wm_updates, batch_size = batch_size, horizon = 10, mixture = [(0.45, dict(filter_fields = dict(has_moved = True), window_filter_mode = 'any')), (0.55, dict())], device = dev)
        h10, out_ckpt = eval_wm_h10(wm, build_heldout_push_tasks(fp_mod, seed = 999), dev), out_path / 'wm_checkpoint.pt'
        torch.save(dict(num_wm_members = 3, wm_dim_hidden = 256, wm_depth = 3, world_model = wm.state_dict(), env_steps = all_obs.shape[0] * ep_len, h10 = h10), out_ckpt)
        print(f'Saved Without-Empowerment WM ({all_obs.shape[0] * ep_len:,} steps, H10={h10["h10_blk_px"]}px / {h10["h10_rot_deg"]}deg)', flush = True)
        return dict(out = str(out_ckpt), h10 = h10)

def train_task(
    use_empowerment: bool = True, sea_ckpt: str = 'runs/sea_pusht_supermimic_state/checkpoint.pt', no_emp_wm_ckpt: str = 'runs/no_emp_pretrain_state/wm_checkpoint.pt',
    x_jepa_dir: str = '../x-jepa', out_dir: str = 'runs/sea_supermimic_sparse_emp', device: str = 'auto', win_cov: float = 0.85, target_sr: float = 95.0,
    max_cycles: int = 40, max_env_steps: int = 0, cold_start_eps: int = 256, cold_start_steps: int = 120, eval_tasks: int = 40, max_steps: int = 80, batch_size: int = 256, seed: int = 42
):
    """Stage 2: Zero-custom-geometry binary-sparse PushT solver (WM + Critic + Policy + Value-Net Guided CEM)."""
    dev, fp_mod, out_path = setup_run(x_jepa_dir, out_dir, device, seed)
    discount, epistemic_weight = 0.97, 0.08
    sea_bundle, world_model, num_wm, comp, dim_goal, arm_label = load_stage2_world_model(use_empowerment, sea_ckpt, no_emp_wm_ckpt, dev)
    goal_feat = (lambda s: comp.encode_detached(s)) if exists(comp) else (lambda s: s)
    wm_trainer = WorldModelTrainer(world_model, lr = 1e-4, weight_decay = 1e-3, max_grad_norm = 1.0, lr_end = 2.5e-5, total_steps = max(1, max_cycles * 16))
    win_net, crl_net = BinaryWinNet(STATE_DIM).to(dev), ContrastiveValueNet(STATE_DIM, dim_goal).to(dev)
    task_actor, task_critic = BetaActor(STATE_DIM, dim_hidden = 192, depth = 3).to(dev), TwinCritic(STATE_DIM, dim_hidden = 192, depth = 2).to(dev)

    def sparse_rew(next_s: Tensor, refs, **_) -> Tensor:
        win_zg, s_init, w_crl = refs['win_zg'], refs['s_init'], float(refs.get('w_crl', 0.5))
        with frozen(win_net, eval = True), frozen(crl_net, eval = True):
            rew = float(refs.get('w_win', 1.0)) * win_net.prob(next_s)
            if exists(win_zg) and win_zg.shape[0] > 0 and w_crl > 0.0:
                v = crl_net.value_from_zg(cat((s_init[:, None, :], next_s), dim = 1), win_zg)
                rew = rew + w_crl * 0.15 * (discount * v[:, 1:] - v[:, :-1])
        return rew
    def sparse_term(next_s: Tensor, _refs = None) -> Tensor:
        with frozen(win_net, eval = True):
            return win_net.prob(next_s)
    task_sm = make_supermimic(task_actor, world_model, task_critic, dev, reward_fn = sparse_rew, termination_fn = sparse_term, discount_factor = discount, epistemic_penalty_weight = epistemic_weight if num_wm > 1 else 0.0)
    win_opt, crl_opt = AdamW(win_net.parameters(), lr = 1e-3, weight_decay = 1e-4), AdamW(crl_net.parameters(), lr = 1e-3, weight_decay = 1e-4)
    actor_opt, critic_opt = AdamW(task_actor.parameters(), lr = 5e-4, betas = (0.9, 0.95), weight_decay = 1e-5), AdamW(task_critic.parameters(), lr = 1e-3, weight_decay = 1e-5)
    actor_sch = CosineAnnealingLR(actor_opt, T_max = max(1, max_cycles * 44), eta_min = 1e-4)
    test_push, eval_init, max_ep_len = build_heldout_push_tasks(fp_mod, seed = 999), build_docking_tasks(eval_tasks, seed = 2025), max(max_steps, cold_start_steps)
    mem = SparseMemory(2048, max_ep_len, dim_goal, goal_feat, dev)

    with tempfile.TemporaryDirectory(prefix = 'sea_sm_sparse_') as tmp:
        task_buf, ret_buf = make_buffer(Path(tmp) / 'task_buf', 4096, max_ep_len, TASK_FIELDS), make_buffer(Path(tmp) / 'ret_buf', 1024, max_ep_len, TASK_FIELDS)
        @torch.no_grad()
        def win_goal_embeds(max_k: int = 128) -> Tensor | None:
            if not mem.win_states:
                return None
            with temp_eval(crl_net):
                return crl_net.psi(goal_feat(stack(list(mem.win_states)[-max_k:]).to(dev)))
        def make_cem(n: int, win_zg: Tensor, **kw):
            return make_value_cem_policy(n, world_model, win_net, task_sm.target_critic, crl_net, win_zg, len(mem.win_states), task_actor = task_actor if len(mem.win_eps) >= 6 else None, sea_bundle = sea_bundle, device = dev, discount = discount, unc_weight = epistemic_weight, **kw)
        def train_contrastive(steps: int):
            if mem.size < 16:
                return
            crl_net.train()
            labels = arange(512, device = dev)
            for _ in range(steps):
                s_cur, g_fut = mem.sample_crl_pairs(512)
                logits = -torch.cdist(crl_net.phi(s_cur), crl_net.psi(g_fut))
                step_opt(crl_opt, 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)), crl_net.parameters(), clip = 5.0)
        def train_win_net(steps: int):
            if not mem.win_states or task_buf.num_episodes < 4:
                return
            win_net.train()
            pos, hard_neg = stack(list(mem.win_states)).to(dev), (cat(list(mem.hard_negs)).to(dev) if mem.hard_negs else None)
            jitter = max(0.0015, 0.006 * (1.0 - min(1.0, len(mem.win_states) / 48.0)))
            n_pos, n_hard = max(16, int(batch_size * 0.15)), (int(batch_size * 0.35) if exists(hard_neg) and len(hard_neg) >= 8 else 0)
            mix = [(0.75, dict(max_age = 384 * max_steps)), (0.25, dict())]
            for _ in range(steps):
                x_pos = pos[torch.randint(0, len(pos), (n_pos,), device = dev)] + jitter * torch.randn(n_pos, STATE_DIM, device = dev)
                rep = sample_buf(task_buf, batch_size - n_pos - n_hard, dev, timestep_level = True, mixture = mix, fields = ('next_state', 'done'))
                x_neg = cat((hard_neg[torch.randint(0, len(hard_neg), (n_hard,), device = dev)], rep.next_state)) if n_hard > 0 else rep.next_state
                y_neg = cat((torch.zeros(n_hard, device = dev), rep.done)) if n_hard > 0 else rep.done
                step_opt(win_opt, win_net.bce_loss(cat((x_pos, x_neg)), cat((torch.ones(n_pos, device = dev), y_neg))), win_net.parameters(), clip = 2.0)
        def train_real_critic(steps: int, win_frac: float = 0.25):
            task_critic.train()
            n_win, mix = max(16, int(batch_size * win_frac)), [(0.65, dict(max_age = 384 * max_steps)), (0.35, dict())]
            for _ in range(steps):
                ws, wr, wd, wmask = mem.sample_win_windows(n_win, 20)
                rep = sample_buf(task_buf, batch_size - n_win, dev, horizon = 20, mixture = mix, replacement = True, fields = ('state', 'next_state', 'reward', 'done'))
                update_critic(task_sm, task_critic, critic_opt, cat((ws, cat((rep.state, rep.next_state[:, -1:]), dim = 1))), cat((wr, rep.reward)), pred_terminal = cat((wd, rep.done)), mask = cat((wmask, torch.ones_like(rep.reward))))
        def run_eval(cyc: int, steps: int, *, return_trajs: bool = False):
            h10 = eval_wm_h10(world_model, test_push, dev)
            pi_ev = rollout_sparse_env(fp_mod, eval_init, make_reactive_policy(task_actor, eval_tasks, deterministic = True, device = dev), device = dev, win_cov = win_cov, max_steps = max_steps, seed = seed, return_trajs = return_trajs)
            win_zg = win_goal_embeds()
            cem_ev = rollout_sparse_env(fp_mod, eval_init, make_cem(eval_tasks, win_zg, seed = seed), device = dev, win_cov = win_cov, max_steps = max_steps, seed = seed, return_trajs = return_trajs) if (exists(win_zg) and len(mem.win_states) >= 2) else pi_ev
            ps, cs = summarize_sparse(pi_ev), summarize_sparse(cem_ev)
            row = dict(cycle = cyc, env_steps = steps, **h10, **{f'pi_{k}': v for k, v in ps.items()}, **{f'cem_{k}': v for k, v in cs.items()}, total_wins = mem.total_wins)
            print(f'{cyc:3d} | {steps:7d} | H10={row["h10_blk_px"]:4.1f}px | piSR={row["pi_sr_pct"]:5.1f}% | cemSR={row["cem_sr_pct"]:5.1f}% | cov={row["cem_mean_cov"]*100:5.1f}% | wins={mem.total_wins:5d} | {time.perf_counter() - t0:5.0f}s', flush = True)
            return (row, pi_ev, cem_ev) if return_trajs else row

        t0, total_steps, crl_ready = time.perf_counter(), 0, False
        def collect(num_eps: int, policy_fn, task_seed: int, roll_seed: int, *, ep_steps: int = max_steps, to_ret: bool = False):
            nonlocal total_steps
            res = rollout_sparse_env(fp_mod, build_docking_tasks(num_eps, task_seed), policy_fn, device = dev, win_cov = win_cov, max_steps = ep_steps, seed = roll_seed)
            mem.ingest(res, task_buf, ret_buf, to_ret = to_ret)
            total_steps += res['env_steps']

        print(f'\n=== Pure Binary-Sparse PushT (cov>={win_cov:.2f}, Zero Geometry) | {arm_label} | M={num_wm}, dev={dev} ===', flush = True)
        rows = [run_eval(0, 0)]
        plot_sparse_curves(rows, out_path / 'sparse_sr_over_time.png', win_cov = win_cov, target_sr = target_sr)
        wm_mix = [(0.55, dict(filter_fields = dict(has_moved = True), window_filter_mode = 'any')), (0.45, dict())]

        for cyc in range(1, max_cycles + 1):
            if max_env_steps > 0 and total_steps >= max_env_steps:
                break
            if len(mem.win_states) < 2:
                # cold-start exploration until first binary wins (r = 1) are discovered
                collect(cold_start_eps, make_explore_policy(cold_start_eps, sea_bundle = sea_bundle, device = dev, seed = seed + 700 + cyc), seed + 500 + cyc * 97, seed + 700 + cyc, ep_steps = cold_start_steps, to_ret = True)
                if mem.size >= 64:
                    train_contrastive(800 if not crl_ready else 180)
                    crl_ready = True
                if len(mem.win_states) >= 2:
                    train_win_net(80)
                    train_real_critic(48, win_frac = 0.50)
            else:
                # value-net guided cem + reactive pi_task + exploration collection
                collect(48, make_cem(48, win_goal_embeds(), pop = 96, action_noise = 0.08, explore_stuck = True, seed = seed + 2000 + cyc), seed + 1000 + cyc * 37, seed + 2000 + cyc)
                if len(mem.win_eps) >= 4:
                    collect(48, make_reactive_policy(task_actor, 48, deterministic = False, det_frac = 0.25, device = dev), seed + 3000 + cyc * 41, seed + 4000 + cyc)
                collect(16, make_explore_policy(16, sea_bundle = sea_bundle, device = dev, seed = seed + 6000 + cyc), seed + 5000 + cyc * 53, seed + 6000 + cyc, to_ret = True)

                # world model fine-tuning with retention replay
                if task_buf.num_episodes >= 16:
                    n_ret = 8 if ret_buf.num_episodes >= 16 else 0
                    fit_wm(wm_trainer, task_buf, 16 - n_ret, batch_size = batch_size, horizon = 10, mixture = wm_mix, device = dev)
                    fit_wm(wm_trainer, ret_buf, n_ret, batch_size = batch_size, horizon = 10, mixture = wm_mix, device = dev)
                train_contrastive(180)
                train_win_net(80)
                train_real_critic(48, win_frac = 0.25)

                # supermimic imagined bptt policy + critic updates
                win_zg, w_crl_bptt = win_goal_embeds(), 1.0 - 0.72 * min(1.0, len(mem.win_states) / 16.0)
                win_obs, win_act = cat([e[0][:-1] for e in mem.win_eps])[-40_000:], cat([e[1] for e in mem.win_eps])[-40_000:]
                task_actor.train()
                for _ in range(44):
                    s0 = sample_buf(task_buf, batch_size, dev, timestep_level = True, fields = ('state',)).state
                    roll = task_sm(s0, references = dict(s_init = s0, win_zg = win_zg, w_win = 1.0, w_crl = w_crl_bptt), num_rollout_timesteps = 18)
                    a_loss = task_sm.actor_loss(roll.rewards, pred_terminal = roll.terminals, final_state = roll.states[:, -1], uncertainties = roll.uncertainties, actions = roll.actions) - 0.005 * task_actor.entropy(roll.states[:, :-1].detach()).mean()
                    if len(win_obs) >= 32:
                        idx = torch.randint(0, len(win_obs), (batch_size,))
                        a_loss = a_loss + 0.60 * (task_actor.mean_action(win_obs[idx].to(dev)) - win_act[idx].to(dev)).square().mean()
                    step_opt(actor_opt, a_loss, task_actor.parameters(), sch = actor_sch)
                    with torch.no_grad():
                        p_im = sparse_term(roll.states[:, 1:].detach())
                    ir = (p_im - 0.25 * task_sm.epistemic_penalty_weight * roll.uncertainties.detach()).clamp(min = 0.0) if (exists(roll.uncertainties) and task_sm.epistemic_penalty_weight > 0.0) else p_im
                    update_critic(task_sm, task_critic, critic_opt, roll.states, ir, pred_terminal = p_im)

            ev = run_eval(cyc, total_steps)
            rows.append(ev)
            plot_sparse_curves(rows, out_path / 'sparse_sr_over_time.png', win_cov = win_cov, target_sr = target_sr)
            (out_path / 'task_results.json').write_text(json.dumps(dict(arm = arm_label, use_empowerment = use_empowerment, win_cov = win_cov, target_sr = target_sr, rows = rows, elapsed_sec = round(time.perf_counter() - t0, 1)), indent = 2))
            solved = ev['cem_sr_pct'] > target_sr if target_sr < 100.0 else ev['cem_sr_pct'] >= 100.0
            if solved and max_env_steps <= 0:
                print(f'>>> SOLVED! Value-Net Guided CEM hit {ev["cem_sr_pct"]:.1f}% > {target_sr:.1f}% SR at {total_steps:,} steps (cycle {cyc})!', flush = True)
                break
        _, last_pi, last_cem = run_eval(rows[-1]['cycle'], total_steps, return_trajs = True)
        slug, idx = ('emp' if use_empowerment else 'no_emp'), list(range(min(8, eval_tasks)))
        render_rollout_grid(fp_mod, last_cem, idx, out_path / f'sparse_value_cem_{slug}')
        render_rollout_grid(fp_mod, last_pi, idx, out_path / f'sparse_pi_task_{slug}')
        torch.save(dict(use_empowerment = use_empowerment, win_cov = win_cov, world_model = world_model.state_dict(), win_net = win_net.state_dict(), crl_net = crl_net.state_dict(), task_actor = task_actor.state_dict(), task_critic = task_critic.state_dict(), rows = rows), out_path / 'task_checkpoint.pt')
        print(f'Saved {arm_label} results & MP4/GIF videos to {out_path} ({time.perf_counter() - t0:.1f}s)', flush = True)
        return rows

def compare(emp_json: str = 'runs/sea_supermimic_sparse_emp/task_results.json', no_emp_json: str = 'runs/sea_supermimic_sparse_no_emp/task_results.json', out_png: str = 'runs/sea_supermimic_sparse_comparison.png'):
    emp = json.loads(Path(emp_json).read_text())
    no_emp = json.loads(Path(no_emp_json).read_text()) if Path(no_emp_json).exists() else None
    plot_sparse_curves(emp['rows'], Path(out_png), no_emp_rows = no_emp['rows'] if exists(no_emp) else None, win_cov = float(emp.get('win_cov', 0.85)), target_sr = float(emp.get('target_sr', 95.0)))
    print(f'Rendered comparison chart to {out_png}', flush = True)

def run(x_jepa_dir: str = '../x-jepa', out_dir: str = 'runs/sea_supermimic', device: str = 'auto', rounds: int = 120, max_cycles: int = 40, target_sr: float = 95.0, win_cov: float = 0.85, seed: int = 42):
    """End-to-end SEA vs Without-Empowerment benchmark: >95% SR policy videos + comparison curves."""
    root = Path(out_dir)
    sea_dir, no_emp_wm_dir, emp_dir, base_dir = root / 'stage1_sea', root / 'stage1_no_emp', root / 'task_sea', root / 'task_no_emp'
    sea_hist = train(x_jepa_dir = x_jepa_dir, out_dir = str(sea_dir), device = device, rounds = rounds, seed = seed)
    pretrain_no_emp(x_jepa_dir = x_jepa_dir, out_dir = str(no_emp_wm_dir), device = device, target_env_steps = max(1024, sea_hist[-1]['env_steps']), wm_updates = 300 + rounds * 16, seed = seed)
    emp_rows = train_task(use_empowerment = True, sea_ckpt = str(sea_dir / 'checkpoint.pt'), x_jepa_dir = x_jepa_dir, out_dir = str(emp_dir), device = device, win_cov = win_cov, target_sr = target_sr, max_cycles = max_cycles, seed = seed)
    base_rows = train_task(use_empowerment = False, no_emp_wm_ckpt = str(no_emp_wm_dir / 'wm_checkpoint.pt'), x_jepa_dir = x_jepa_dir, out_dir = str(base_dir), device = device, win_cov = win_cov, target_sr = target_sr, max_cycles = max_cycles, max_env_steps = max(1, emp_rows[-1]['env_steps']), seed = seed)
    curves_png = root / 'sea_vs_baseline_curves.png'
    compare(str(emp_dir / 'task_results.json'), str(base_dir / 'task_results.json'), str(curves_png))
    print(f'=== Done | SEA: {emp_rows[-1]["cem_sr_pct"]:.1f}% CEM / {emp_rows[-1]["pi_sr_pct"]:.1f}% pi vs Baseline: {base_rows[-1]["cem_sr_pct"]:.1f}% CEM / {base_rows[-1]["pi_sr_pct"]:.1f}% pi ===\nVideos: {emp_dir / "sparse_value_cem_emp.mp4"} , {emp_dir / "sparse_pi_task_emp.mp4"} | Curves: {curves_png}', flush = True)

if __name__ == '__main__':
    commands = dict(run = run, train = train, task = train_task, pretrain_no_emp = pretrain_no_emp, compare = compare)
    fire.Fire(commands if (len(sys.argv) > 1 and sys.argv[1] in commands) else run)
