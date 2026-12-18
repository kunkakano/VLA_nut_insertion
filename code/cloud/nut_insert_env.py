"""RLinf environment: NutAssemblyRound (robosuite) for the perturbed
"precise insertion" task (nut-on-peg).

Interface follows RLinf's EnvWorker expectations (see rlinf/envs/d4rl/d4rl_env.py):
  - __init__(cfg, num_envs, seed_offset, total_num_processes, worker_info)
  - reset(env_idx=None, reset_state_ids=None) -> (obs_dict, infos)
  - step(actions, auto_reset=True) -> (obs_dict, rewards[B], terminations[B], truncations[B], infos)
  - chunk_step(chunk_actions) -> (obs_list, chunk_rewards[B,K], chunk_terms, chunk_truncs, infos_list)
  - update_reset_state_ids(), is_start, elapsed_steps, info_logging_keys, close()

Observation dict matches what FluxVLA's RL observation adapter consumes:
  {'main_images': uint8 [B,224,224,3], 'wrist_images': uint8 [B,224,224,3],
   'states': float32 [B,8], 'task_descriptions': [str]*B}

Reward (adapted from portfolio doc 04, for nut-on-peg):
  r = -w_dist * ||nut_xy - peg_xy||
      + w_lift * I[lifted] * max(0, 1 - d / near_radius)
      + w_success * (first success bonus, one-time)
      - w_contact * contact_force_norm            (optional, currently unused = 0)
"""

import copy
import time
from typing import Any, Optional, Union

import gym
import numpy as np
import torch

import robosuite as suite
from robosuite.controllers import load_controller_config

LANGUAGE = 'insert the nut onto the peg'
NUT_BODY = 'RoundNut_main'
PEG_BODY = 'peg2'
IMG_SIZE = 224
CONTROL_FREQ = 20
PERTURB_SHIFT = {'light': 0.01, 'medium': 0.02, 'heavy': 0.03}
PERTURB_FORCE = {'light': 0.23, 'medium': 0.27, 'heavy': 0.30}
PERTURB_FORCE_STEPS = 2
SUCCESS_HOLD_STEPS = 10
LIFT_Z = 0.95
TABLE_Z = 0.83


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if hasattr(cfg, key):
        try:
            return getattr(cfg, key)
        except Exception:
            pass
    if hasattr(cfg, 'get'):
        try:
            return cfg.get(key, default)
        except Exception:
            pass
    return default


def _to_tensor(value: Any) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value
    return torch.as_tensor(np.asarray(value))


def _list_of_dicts_to_dict_of_lists(items: list[dict]) -> dict:
    out = {}
    for key in items[0]:
        out[key] = [item[key] for item in items]
    return out


class _NutSingle:
    """One robosuite NutAssemblyRound env + obs helpers."""

    def __init__(self, horizon: int = 3000):
        cc = load_controller_config(default_controller='OSC_POSE')
        self.env = suite.make(
            env_name='NutAssemblyRound',
            robots='Panda',
            controller_configs=cc,
            has_renderer=False,
            has_offscreen_renderer=True,
            use_camera_obs=True,
            camera_names=['agentview', 'robot0_eye_in_hand'],
            camera_heights=IMG_SIZE,
            camera_widths=IMG_SIZE,
            camera_depths=False,
            render_camera='agentview',
            horizon=int(horizon),
            control_freq=CONTROL_FREQ,
        )
        self.nut_id = self.env.sim.model.body_name2id(NUT_BODY)
        self.peg_id = self.env.sim.model.body_name2id(PEG_BODY)

    def reset(self, seed: int):
        np.random.seed(int(seed) % (2 ** 31 - 1))
        return self.env.reset()

    def step(self, action):
        return self.env.step(action)

    def fields(self, obs):
        q = np.asarray(self.env.robots[0]._joint_positions,
                       dtype=np.float32).reshape(7)
        g = np.asarray(obs['robot0_gripper_qpos'], dtype=np.float32)
        state = np.concatenate([q, [g[0] - g[1]]]).astype(np.float32)
        agent = np.ascontiguousarray(obs['agentview_image'][::-1]).astype(
            np.uint8)
        wrist = np.ascontiguousarray(
            obs['robot0_eye_in_hand_image'][::-1]).astype(np.uint8)
        return agent, wrist, state

    def nut_xyz(self):
        return self.env.sim.data.body_xpos[self.nut_id].copy()

    def peg_xyz(self):
        return self.env.sim.data.body_xpos[self.peg_id].copy()

    def success(self) -> bool:
        return bool(self.env._check_success())

    def close(self):
        self.env.close()


class NutInsertEnv(gym.Env):
    """Vectorized (in-process) NutAssemblyRound env with RLinf chunk API."""

    def __init__(
        self,
        cfg: Any,
        num_envs: int = 1,
        seed_offset: int = 0,
        total_num_processes: int = 1,
        worker_info: Any = None,
        record_metrics: bool = True,
    ):
        self.total_num_processes = int(total_num_processes)
        self.worker_info = worker_info
        self.seed_offset = int(seed_offset)
        self.cfg = cfg
        self.num_envs = int(num_envs)
        self.seed = int(_cfg_get(cfg, 'seed', 0)) + int(seed_offset)
        self.auto_reset = bool(_cfg_get(cfg, 'auto_reset', False))
        self.ignore_terminations = bool(_cfg_get(cfg, 'ignore_terminations', False))
        self.is_eval = bool(_cfg_get(cfg, 'is_eval', False))
        self.group_size = max(1, int(_cfg_get(cfg, 'group_size', 1)))
        self.num_group = max(1, self.num_envs // self.group_size)
        self.use_fixed_reset_state_ids = bool(
            _cfg_get(cfg, 'use_fixed_reset_state_ids', False))
        self.use_ordered_reset_state_ids = bool(
            _cfg_get(cfg, 'use_ordered_reset_state_ids', False))
        self.specific_reset_id = _cfg_get(cfg, 'specific_reset_id', None)
        self.max_episode_steps = int(
            _cfg_get(cfg, 'max_episode_steps', 1500))
        self.record_metrics = bool(record_metrics)
        self.video_cfg = _cfg_get(cfg, 'video_cfg', None)
        self._save_video = bool(_cfg_get(self.video_cfg, 'save_video', False))
        self.task_descriptions = [LANGUAGE] * self.num_envs

        # ----- reward weights (doc 04 adapted) -----
        rew = _cfg_get(cfg, 'reward_weights', None) or {}
        self.w_dist = float(_cfg_get(rew, 'dist', 1.0))
        self.w_lift = float(_cfg_get(rew, 'lift', 2.0))
        self.w_success = float(_cfg_get(rew, 'success', 5.0))
        self.w_contact = float(_cfg_get(rew, 'contact', 0.0))
        self.near_radius = float(_cfg_get(rew, 'near_radius', 0.10))
        # ----- perturbation (training only) -----
        pert = _cfg_get(cfg, 'perturbation', None) or {}
        self.pert_enabled = bool(_cfg_get(pert, 'enabled', False))
        self.pert_prob = float(_cfg_get(pert, 'prob', 0.5))
        self.pert_kinds = list(_cfg_get(pert, 'kinds', ['shift']))
        self.pert_levels = list(_cfg_get(pert, 'levels', ['light', 'medium', 'heavy']))
        self.pert_trigger_z = float(_cfg_get(pert, 'trigger_z', LIFT_Z))
        self._pert_rng = np.random.default_rng(seed=self.seed * 1000003 + 17)

        horizon = max(self.max_episode_steps * 2 + 50, 2000)
        self.envs = [_NutSingle(horizon=horizon) for _ in range(self.num_envs)]
        self._latest_obs: list[Any] = [None] * self.num_envs
        self._elapsed_steps = np.zeros((self.num_envs,), dtype=np.int32)
        self._generator = np.random.default_rng(seed=self.seed)
        self.start_idx = 0
        self.reset_state_ids = np.zeros((self.num_envs,), dtype=np.int64)
        self.update_reset_state_ids()

        # per-env episode bookkeeping
        self._success_once = np.zeros((self.num_envs,), dtype=bool)
        self._success_bonus_given = np.zeros((self.num_envs,), dtype=bool)
        self._hold = np.zeros((self.num_envs,), dtype=np.int32)
        self._returns = np.zeros((self.num_envs,), dtype=np.float64)
        self._episode_len = np.zeros((self.num_envs,), dtype=np.int64)
        self._success_episode_len = np.zeros((self.num_envs,), dtype=np.int64)
        self._prev_step_reward = np.zeros((self.num_envs,), dtype=np.float32)
        self._lifted = np.zeros((self.num_envs,), dtype=bool)
        self._pert_injected = np.zeros((self.num_envs,), dtype=bool)
        self._pert_plan = [None] * self.num_envs
        self._force_steps_left = np.zeros((self.num_envs,), dtype=np.int32)
        self._is_start = True
        self._last_obs: Optional[dict] = None

    # ---------------------------------------------------------------- utils
    @property
    def is_start(self) -> bool:
        return self._is_start

    @is_start.setter
    def is_start(self, value: bool) -> None:
        self._is_start = bool(value)

    @property
    def elapsed_steps(self) -> np.ndarray:
        return self._elapsed_steps

    @property
    def info_logging_keys(self) -> list:
        return []

    def close(self) -> None:
        for env in self.envs:
            try:
                env.close()
            except Exception:
                pass

    def update_reset_state_ids(self) -> None:
        if self.is_eval or self.use_ordered_reset_state_ids:
            ids = np.arange(self.start_idx, self.start_idx + self.num_group,
                            dtype=np.int64)
            self.start_idx += self.num_group
        else:
            ids = self._generator.integers(
                0, high=np.iinfo(np.int32).max, size=(self.num_group,),
                dtype=np.int64)
        self.reset_state_ids = np.repeat(ids, self.group_size)[:self.num_envs]

    def _sample_reset_state_ids(self, env_idx: np.ndarray) -> np.ndarray:
        if self.use_fixed_reset_state_ids:
            return self.reset_state_ids[env_idx]
        if self.is_eval or self.use_ordered_reset_state_ids:
            return np.arange(self.start_idx, self.start_idx + len(env_idx),
                             dtype=np.int64)
        return self._generator.integers(
            0, high=np.iinfo(np.int32).max, size=(len(env_idx),),
            dtype=np.int64)

    def _reset_one(self, i: int, state_id: int) -> None:
        env = self.envs[i]
        obs = env.reset(self.seed * 1000003 + int(state_id))
        self._latest_obs[i] = obs
        self._elapsed_steps[i] = 0
        self._success_once[i] = False
        self._success_bonus_given[i] = False
        self._hold[i] = 0
        self._returns[i] = 0.0
        self._episode_len[i] = 0
        self._success_episode_len[i] = 0
        self._prev_step_reward[i] = 0.0
        self._lifted[i] = False
        self._pert_injected[i] = False
        self._force_steps_left[i] = 0
        # decide this episode's perturbation plan
        plan = None
        if self.pert_enabled and self._pert_rng.random() < self.pert_prob:
            kind = str(self.pert_kinds[int(self._pert_rng.integers(
                len(self.pert_kinds)))])
            level = str(self.pert_levels[int(self._pert_rng.integers(
                len(self.pert_levels)))])
            plan = (kind, level, float(self._pert_rng.uniform(0, 2 * np.pi)))
        self._pert_plan[i] = plan

    def _wrap_obs(self, obs_list: list) -> dict:
        fields = [self.envs[i].fields(obs_list[i])
                  for i in range(self.num_envs)]
        agents = np.stack([f[0] for f in fields])
        wrists = np.stack([f[1] for f in fields])
        states = np.stack([f[2] for f in fields])
        return {
            'main_images': torch.as_tensor(agents, dtype=torch.uint8),
            'wrist_images': torch.as_tensor(wrists, dtype=torch.uint8),
            'states': torch.as_tensor(states, dtype=torch.float32),
            'task_descriptions': list(self.task_descriptions),
        }

    def _ops(self):
        return getattr(self.envs[0].env, 'robots', None)

    # ------------------------------------------------------------- injection
    def _maybe_perturb(self, i: int) -> None:
        if not self._pert_injected[i] and self._pert_plan[i] is not None:
            nut = self.envs[i].nut_xyz()
            if nut[2] > self.pert_trigger_z:
                kind, level, ang = self._pert_plan[i]
                env = self.envs[i].env
                if kind == 'shift':
                    r = PERTURB_SHIFT[level]
                    adr = env.sim.model.jnt_qposadr[
                        env.sim.model.body_jntadr[self.envs[i].nut_id]]
                    env.sim.data.qpos[adr] += r * np.cos(ang)
                    env.sim.data.qpos[adr + 1] += r * np.sin(ang)
                    env.sim.forward()
                elif kind == 'force':
                    f = PERTURB_FORCE[level]
                    env.sim.data.xfrc_applied[
                        self.envs[i].nut_id, :3] = (
                            f * np.cos(ang), f * np.sin(ang), 0.0)
                    self._force_steps_left[i] = PERTURB_FORCE_STEPS
                self._pert_injected[i] = True

    def _clear_force(self, i: int) -> None:
        self.envs[i].env.sim.data.xfrc_applied[
            self.envs[i].nut_id, :3] = 0.0

    # ---------------------------------------------------------------- one step
    def _step_one(self, i: int, action: np.ndarray):
        env = self.envs[i]
        self._maybe_perturb(i)
        if self._force_steps_left[i] > 0:
            self._force_steps_left[i] -= 1
            if self._force_steps_left[i] == 0:
                self._clear_force(i)
        obs, _reward, _done, _info = env.step(
            np.clip(action, -1.0, 1.0).astype(np.float32))
        self._latest_obs[i] = obs
        self._elapsed_steps[i] += 1
        self._episode_len[i] += 1

        nut = env.nut_xyz()
        peg = env.peg_xyz()
        d = float(np.linalg.norm(nut[:2] - peg[:2]))
        lifted = bool(nut[2] > LIFT_Z)
        raw_success = env.success()
        if raw_success:
            self._hold[i] += 1
        else:
            self._hold[i] = 0
        success = bool(raw_success and self._hold[i] >= SUCCESS_HOLD_STEPS)
        terminated = success

        r = 0.0
        if not self._success_once[i]:
            r -= self.w_dist * d
            if lifted:
                r += self.w_lift * max(0.0, 1.0 - d / self.near_radius)
            if success:
                r += self.w_success
                self._success_bonus_given[i] = True
        if success:
            self._success_once[i] = True
            if self._success_episode_len[i] == 0:
                self._success_episode_len[i] = self._elapsed_steps[i]
        self._returns[i] += r
        self._prev_step_reward[i] = r
        truncated = self._elapsed_steps[i] >= self.max_episode_steps

        n = self.num_envs
        episode = {
            'success_once': torch.as_tensor(self._success_once.copy()),
            'return': torch.as_tensor(self._returns.copy(), dtype=torch.float32),
            'episode_len': torch.as_tensor(self._episode_len.astype(np.float32)),
            'reward': torch.as_tensor(
                self._returns / np.maximum(self._episode_len, 1),
                dtype=torch.float32),
        }
        infos: dict = {'episode': episode}
        if self.ignore_terminations:
            infos['episode']['success_at_end'] = torch.as_tensor(
                np.asarray([terminated], dtype=bool))
            terminated_out = False
        else:
            terminated_out = bool(terminated)
        return (obs, torch.tensor(r, dtype=torch.float32),
                torch.tensor(terminated_out, dtype=torch.bool),
                torch.tensor(bool(truncated), dtype=torch.bool), infos)

    # ------------------------------------------------------------------ reset
    def reset(self, env_idx: Optional[Union[int, list, np.ndarray]] = None,
              reset_state_ids: Optional[np.ndarray] = None):
        if env_idx is None:
            env_idx_arr = np.arange(self.num_envs, dtype=np.int64)
        else:
            env_idx_arr = np.asarray(env_idx, dtype=np.int64).reshape(-1)
        if reset_state_ids is None:
            reset_state_ids = self._sample_reset_state_ids(env_idx_arr)
        for j, i in enumerate(env_idx_arr):
            self._reset_one(int(i), int(reset_state_ids[j]))
        obs_dict = self._wrap_obs(self._latest_obs)
        self._last_obs = obs_dict
        self._is_start = False
        return obs_dict, {}

    # ------------------------------------------------------------------- step
    def step(self, actions, auto_reset: bool = True):
        acts = (actions.detach().cpu().numpy()
                if isinstance(actions, torch.Tensor)
                else np.asarray(actions))
        if acts.ndim == 1:
            acts = acts[None, :]
        rewards = np.zeros((self.num_envs,), dtype=np.float32)
        terminations = np.zeros((self.num_envs,), dtype=bool)
        truncations = np.zeros((self.num_envs,), dtype=bool)
        for i in range(self.num_envs):
            _, r, term, trunc, _ = self._step_one(i, acts[i])
            rewards[i] = float(r)
            terminations[i] = bool(term)
            truncations[i] = bool(trunc)
        obs_dict = self._wrap_obs(self._latest_obs)
        # global episode info for the batch (after all envs stepped)
        infos = {'episode': {
            'success_once': torch.as_tensor(self._success_once.copy()),
            'return': torch.as_tensor(self._returns.copy(), dtype=torch.float32),
            'episode_len': torch.as_tensor(self._episode_len.astype(np.float32)),
            'reward': torch.as_tensor(
                self._returns / np.maximum(self._episode_len, 1),
                dtype=torch.float32),
        }}
        if self.ignore_terminations:
            infos['episode']['success_at_end'] = torch.as_tensor(
                terminations.copy())
            terminations = np.zeros_like(terminations)
        if auto_reset and self.auto_reset and np.logical_or(
                terminations, truncations).any():
            obs_dict, infos = self._handle_auto_reset(
                np.logical_or(terminations, truncations), obs_dict, infos)
        self._last_obs = obs_dict
        self._is_start = False
        return (obs_dict, torch.as_tensor(rewards, dtype=torch.float32),
                torch.as_tensor(terminations, dtype=torch.bool),
                torch.as_tensor(truncations, dtype=torch.bool), infos)

    def chunk_step(self, chunk_actions):
        acts = (chunk_actions.detach().cpu().numpy()
                if isinstance(chunk_actions, torch.Tensor)
                else np.asarray(chunk_actions))
        if acts.ndim == 2:
            acts = acts[:, None, :]
        b, k, _ = acts.shape
        assert b == self.num_envs, f'Expected batch={self.num_envs}, got {b}'
        if self._last_obs is None:
            self.reset()
        obs_list, infos_list = [], []
        chunk_rewards, raw_terms, raw_truncs = [], [], []
        for i in range(k):
            obs, reward, term, trunc, infos = self.step(acts[:, i],
                                                        auto_reset=False)
            obs_list.append(obs)
            infos_list.append(infos)
            chunk_rewards.append(reward)
            raw_terms.append(term)
            raw_truncs.append(trunc)
        chunk_rewards = torch.stack(chunk_rewards, dim=1)
        raw_terms = torch.stack(raw_terms, dim=1)
        raw_truncs = torch.stack(raw_truncs, dim=1)
        past_terms = raw_terms.any(dim=1)
        past_truncs = raw_truncs.any(dim=1)
        past_dones = torch.logical_or(past_terms, past_truncs)
        if past_dones.any() and self.auto_reset:
            obs_list[-1], infos_list[-1] = self._handle_auto_reset(
                past_dones.cpu().numpy(), obs_list[-1], infos_list[-1])
        if self.auto_reset or self.ignore_terminations:
            chunk_terms = torch.zeros_like(raw_terms)
            chunk_terms[:, -1] = past_terms
            chunk_truncs = torch.zeros_like(raw_truncs)
            chunk_truncs[:, -1] = past_truncs
        else:
            chunk_terms = raw_terms.clone()
            chunk_truncs = raw_truncs.clone()
        return obs_list, chunk_rewards, chunk_terms, chunk_truncs, infos_list

    def _handle_auto_reset(self, dones, _final_obs, infos):
        final_obs = copy.deepcopy(_final_obs)
        final_info = copy.deepcopy(infos)
        env_idx = np.arange(self.num_envs, dtype=np.int64)[dones]
        if self.is_eval:
            self.update_reset_state_ids()
        reset_state_ids = self._sample_reset_state_ids(env_idx)
        obs, infos = self.reset(env_idx=env_idx, reset_state_ids=reset_state_ids)
        infos['final_observation'] = final_obs
        infos['final_info'] = final_info
        infos['_final_info'] = dones
        infos['_final_observation'] = dones
        infos['_elapsed_steps'] = dones
        return obs, infos
