"""X1W takeaway-bag manipulation as an RL environment for RLinf (stage 2 of RL-Co).

The simulator is the MuJoCo package used to collect the SFT data (~/x1w_collect): a wheel-legged robot with a Piper-L
arm, a takeaway bag, 12 indoor/outdoor scenes and 16 bag colours. Episodes are rebuilt from a seed, so an RL episode
is drawn from the same distribution as the demonstrations, with the bag, scene and colour randomized per reset.

Scope for RL (as agreed): rigid bag only; both tasks (forward = ground -> rear basket, reverse = basket -> ground);
the base is held in place by its position controller, the policy only drives the arm and gripper.

Physics runs on CPU, so this class holds `num_envs` independent simulators and loops over them; RLinf starts several
of these worker processes. Measured on h100: ~95 sim steps/s per simulator, three 224x224 cameras cost ~2% on top.

Action: the 7-d absolute target the SFT policy was trained to emit -- j1..j6 (rad) and the gripper width (m), at
30 Hz. The gripper switches to the constant squeeze force the demonstrations use once a closing command arrives, and
back when it is commanded open, exactly as in the scripted data.

Reward (sparse, following RL-Co for pi05): +0.2 the first time the bag is grasped, +1.0 when it is placed and
released, -0.4 if it leaves the goal afterwards, 0 otherwise.
"""

from __future__ import annotations

import os
import sys
from typing import Optional, Union

import gymnasium as gym
import numpy as np
import torch

from rlinf.utils.logging import get_logger

logger = get_logger()

MAX_QVEL = 1e4          # above this the solve has blown up, whatever MuJoCo reports
GRASP_REWARD = 0.2
PLACE_REWARD = 1.0
DROP_PENALTY = -0.4
ACTION_DIM = 7


def _pin_egl_to_own_gpu() -> str:
    """Render on the GPU this worker was given, not on GPU 0.

    EGL enumerates the physical devices and ignores CUDA_VISIBLE_DEVICES, so every worker's MuJoCo contexts
    land on device 0 by default. With one context per simulator that is enough to exhaust GPU 0 and MuJoCo
    aborts the process from inside render(). MUJOCO_EGL_DEVICE_ID is read when the first context is created.
    """
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    if visible.isdigit():
        os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", visible)
    return os.environ.get("MUJOCO_EGL_DEVICE_ID", "0")


def _share_one_gl_context() -> None:
    """Give every renderer in this process one EGL context instead of one each.

    mujoco.Renderer creates (and on close destroys) its own GL context. With several simulators per process, and
    a new scene -- hence a new renderer -- every episode, a GPU ends up carrying many contexts next to the
    training process, and the renderers abort the worker from inside the GL driver. The processes sharing one
    GPU died together, which is what pointed here.

    All our renderers are the same size, and MuJoCo uploads each model's GL objects into whatever context is
    current, so one context per process serves every model. free() is disabled: the context outlives the
    renderers that borrow it and is released when the process exits.
    """
    from mujoco.rendering.classic import renderer as _r

    if getattr(_r.gl_context, "_x1w_shared", False):
        return
    real_cls = _r.gl_context.GLContext

    class _SharedGLContext:
        _instance = None

        def __new__(cls, width, height):
            if _SharedGLContext._instance is None:
                _SharedGLContext._instance = real_cls(width, height)
                _SharedGLContext._instance.free = lambda: None   # borrowed, never destroyed
            return _SharedGLContext._instance

    _r.gl_context.GLContext = _SharedGLContext
    _r.GLContext = _SharedGLContext
    _r.gl_context._x1w_shared = True


def _import_x1w(sim_path: str):
    """The simulator lives outside RLinf; import it from the collection checkout."""
    if sim_path not in sys.path:
        sys.path.insert(0, sim_path)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("X1W_NO_NAV", "1")
    os.environ.setdefault("X1W_OFFSCREEN", "224x224")
    os.environ.setdefault("X1W_SHADOWSIZE", "1024")
    from x1w.episode import Episode
    from x1w.sim import FPS, HOME

    return Episode, FPS, HOME


def _load_prompts(path: str) -> dict:
    """The prompts the SFT policy was trained with (run/code/prompts.py).

    NOT x1w.episode.TASKS: that is the short scene description used during collection, while training used the long
    arm-only prompts. A different prompt is a different conditioning and the policy would degrade silently.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location("x1w_train_prompts", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return dict(mod.PROMPTS)


def _free_renderer(r) -> None:
    """Release a MuJoCo renderer in an order that cannot abort the process.

    Renderer.close() frees the GL context first and the mjrContext second, so the GL objects are deleted with no
    context current. Every episode builds a new scene, hence a new renderer, so this runs thousands of times a
    run -- and __del__ calls close() again at an arbitrary GC point. Free the mjrContext while its own context is
    current, then the GL context, and blank both so the later close() is a no-op.
    """
    gl, mjr = getattr(r, "_gl_context", None), getattr(r, "_mjr_context", None)
    r._gl_context, r._mjr_context = None, None
    try:
        if gl is not None:
            gl.make_current()
        if mjr is not None:
            mjr.free()
    finally:
        if gl is not None:
            gl.free()


class _OneSim:
    """One simulator: episode setup, 30 Hz chunk execution, cameras and the sparse reward."""

    def __init__(self, env: "X1wEnv", index: int):
        self.env = env
        self.index = index
        self.reseed()
        self.ep = None
        self.renderer = None
        self.steps = 0
        self.broken = False
        self._last = None

    def reseed(self):
        """Restart this simulator's episode stream. Evaluation calls it so every pass sees the same scenes."""
        self.rng = np.random.default_rng(self.env.seed * 1000 + self.index)

    # ---- setup -------------------------------------------------------------
    def reset(self, seed: Optional[int] = None):
        import mujoco

        Episode, FPS, HOME = self.env._x1w
        for attempt in range(self.env.max_reset_attempts):
            task = self.env.tasks[int(self.rng.integers(len(self.env.tasks)))]
            s = int(seed if seed is not None else self.rng.integers(*self.env.seed_range))
            try:
                ep = Episode(task, s, self.env.bag)
                ep.start()
                if task == "forward" and getattr(ep, "no_nav", False):
                    ep.sim.hold_pose = None          # hold the base where it stands, as in the no-nav demos
                    ep.advance(0.3)
                ep.sim.recorder = None
                break
            except Exception as e:  # noqa: BLE001 - an infeasible seed is skipped, as during collection
                logger.debug(f"x1w env {self.index}: seed {s} failed ({type(e).__name__}: {e})")
        else:
            raise RuntimeError(f"no feasible episode after {self.env.max_reset_attempts} seeds")
        self.ep, self.task, self.seed_used = ep, task, s
        self.prompt = self.env.prompts[task]
        if self.renderer is None or self.renderer.model is not ep.sim.m:
            if self.renderer is not None:
                _free_renderer(self.renderer)
                self.renderer = None
            self.renderer = mujoco.Renderer(ep.sim.m, height=self.env.image_size, width=self.env.image_size)
            self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 1
            for cam in ("head_rgb", "lower_rgb", "wrist_rgb"):     # warm up every camera: first render compiles shaders
                self.renderer.update_scene(ep.sim.d, camera=cam)
                self.renderer.render()
        self.steps = 0
        self.grasped = False
        self.placed = False
        self.placed_at = None
        self.opened = False
        self.broken = False
        self._last = None
        self.t0 = ep.sim.t
        return self.observation()

    # ---- observation -------------------------------------------------------
    def state_ok(self) -> bool:
        """Is the physics state still sane?

        A policy is free to drive the arm into the floor or to crush the bag, and MuJoCo answers a diverged
        solve with NaNs or enormous velocities rather than an exception. Rendering such a scene aborts the
        process from inside the GL driver, taking the whole run with it, so check before handing it to the
        renderer and end the episode instead.
        """
        d = self.ep.sim.d
        return bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()
                    and np.abs(d.qvel).max() < MAX_QVEL)

    def observation(self):
        if self.broken and self._last is not None:
            return self._last                      # never render a diverged scene
        s = self.ep.sim
        imgs = {}
        for name, cam in (("head", "head_rgb"), ("lower", "lower_rgb"), ("wrist", "wrist_rgb")):
            self.renderer.update_scene(s.d, camera=cam)
            imgs[name] = self.renderer.render().copy()
        imgs["head"] = np.ascontiguousarray(np.rot90(imgs["head"], k=1))   # upright, as in the training data
        state = np.r_[s.d.qpos[s.aq], s.grip_width()].astype(np.float32)
        self._last = (imgs, state)
        return self._last

    # ---- stepping ----------------------------------------------------------
    def apply(self, action):
        """One 30 Hz control step: absolute joint targets plus the gripper command."""
        s = self.ep.sim
        a = np.asarray(action, dtype=np.float64)
        s.arm_ref = np.clip(a[:6], s.arm_lo, s.arm_hi)
        s.arm_vref = np.zeros(6)
        s.arm_traj = None
        g = float(np.clip(a[6], 0.0, 0.1))
        if s.grip_width() > 0.03:
            self.opened = True
        if not s.grip_squeeze and self.opened and g < 0.02:
            s.grip_squeeze, self.opened = True, False
        elif s.grip_squeeze and g > 0.04:
            s.grip_squeeze = False
            s.grip_ref = float(s.d.qpos[s.fq][0] - s.d.qpos[s.fq][1])
        s.grip_target = g
        n = max(1, int(round(1.0 / self.env.fps / s.dt)))
        s.step(n)
        self.steps += 1
        if not self.broken and not self.state_ok():
            self.broken = True
            logger.warning(f"x1w env {self.index}: physics diverged at step {self.steps} "
                           f"(task={self.task}, seed={self.seed_used}); ending the episode")

    def reward_and_done(self):
        """Sparse staged reward + termination. Also returns the flags RLinf logs."""
        ep, s = self.ep, self.ep.sim
        r = 0.0
        nf = s.finger_contacts()[0]
        # A real grasp, not a brush: both fingers on the bag and the gripper actively squeezing it. The squeeze
        # is what matters -- without it an arm that swings through the bag with the gripper open collects the
        # reward. Do not also require the bag to be off the floor: that would pay the two directions
        # differently, since the reverse bag starts in the basket and never touches the floor.
        holding = nf >= 2 and s.grip_squeeze and s.grip_width() > 0.008
        if holding and not self.grasped:
            self.grasped = True
            r += GRASP_REWARD
        at_goal = self._at_goal()
        released = nf == 0
        if at_goal and released and not self.placed:
            self.placed, self.placed_at = True, self.steps
            r += PLACE_REWARD
        elif self.placed and not at_goal:
            self.placed, self.placed_at = False, None
            r += DROP_PENALTY
        success = bool(self.placed)
        truncated = self.steps >= self.env.max_episode_steps or self.broken
        # Hold the episode open for a moment after the bag is placed: a bag that bounces back out of the basket
        # has to be able to earn the drop penalty, which terminating on the placement step would make unreachable.
        terminated = (success and self.env.terminate_on_success
                      and self.steps - self.placed_at >= self.env.success_dwell_steps)
        info = dict(success=success, grasped=self.grasped, elapsed_steps=self.steps,
                    task=self.task, seed=self.seed_used, diverged=self.broken)
        return r, terminated, truncated, info

    def _at_goal(self):
        """Forward: bag inside the rear basket. Reverse: bag on the ground in front. Uses the collection checks."""
        ep = self.ep
        try:
            ep.check_success()
        except Exception:  # noqa: BLE001 - check_success fills ep.info['result'] and may fail on a broken state
            return False
        res = ep.info.get("result", {})
        return bool(res.get("bag_in_basket") if self.task == "forward" else res.get("bag_on_ground_in_front"))

    def close(self):
        if self.renderer is not None:
            _free_renderer(self.renderer)
            self.renderer = None


class X1wEnv(gym.Env):
    """`num_envs` X1W simulators behind the batched interface RLinf's env workers expect."""

    def __init__(self, cfg, num_envs: int, seed_offset: int, total_num_processes: int, worker_info,
                 record_metrics: bool = True):
        self.cfg = cfg
        self.num_envs = num_envs
        self.seed = int(cfg.seed) + seed_offset
        self.seed_offset = seed_offset
        self.total_num_processes = total_num_processes
        self.worker_info = worker_info
        self.record_metrics = record_metrics

        self.sim_path = str(cfg.get("sim_path", os.path.expanduser("~/x1w_collect")))
        self.bag = str(cfg.get("bag", "rigid"))
        self.tasks = list(cfg.get("tasks", ["forward", "reverse"]))
        self.image_size = int(cfg.get("image_size", 224))
        self.fps = float(cfg.get("control_fps", 30))
        self.max_episode_steps = int(cfg.get("max_episode_steps", 400))
        self.terminate_on_success = bool(cfg.get("terminate_on_success", True))
        self.success_dwell_steps = int(cfg.get("success_dwell_steps", 30))   # 1 s at 30 Hz
        self.auto_reset = bool(cfg.get("auto_reset", True))
        self.ignore_terminations = bool(cfg.get("ignore_terminations", False))
        self.max_reset_attempts = int(cfg.get("max_reset_attempts", 20))
        # the policy only consumes the observation at the end of a chunk; rendering the intermediate ones costs
        # about 4x the physics. Turn this off only when every frame is needed (video recording).
        self.skip_intermediate_renders = bool(cfg.get("skip_intermediate_renders", True))
        self.group_size = int(cfg.get("group_size", 1))
        self.is_eval = bool(cfg.get("is_eval", False))
        self.num_group = max(1, self.num_envs // self.group_size)
        self.video_cfg = cfg.get("video_cfg", None)
        # RL seeds are drawn from a range disjoint from the training and validation seeds of the dataset
        self.seed_range = tuple(cfg.get("seed_range", (7_000_000, 7_999_999)))

        egl_device = _pin_egl_to_own_gpu()
        self._x1w = _import_x1w(self.sim_path)
        _share_one_gl_context()
        self.prompts = _load_prompts(str(cfg.get(
            "prompts_path", "/data/nvme0/lingfang/x1w_sim2real_pi05_20261203/code/prompts.py")))
        self.sims = [_OneSim(self, i) for i in range(num_envs)]
        self._is_start = True
        self._last_obs = None
        self._init_metrics()
        logger.info(f"X1wEnv: {num_envs} sims, bag={self.bag}, tasks={self.tasks}, "
                    f"max_episode_steps={self.max_episode_steps}, seed={self.seed}, egl_device={egl_device}")

    # ---- plumbing RLinf expects -------------------------------------------
    @property
    def device(self):
        return torch.device("cpu")

    @property
    def elapsed_steps(self):
        return torch.tensor([s.steps for s in self.sims], dtype=torch.int32)

    @property
    def total_num_group_envs(self):
        return self.seed_range[1] - self.seed_range[0]

    @property
    def is_start(self):
        return self._is_start

    @is_start.setter
    def is_start(self, value):
        # Rollout sets this before each pass. An evaluation has to compare like with like, so it replays the
        # same episode stream every time; training keeps drawing new scenes.
        if value and self.is_eval:
            for sim in self.sims:
                sim.reseed()
        self._is_start = value

    def update_reset_state_ids(self):
        """No reset-state table here: each reset draws its own seed, scene, colour and direction (see _OneSim)."""

    @property
    def instruction(self):
        return [s.prompt for s in self.sims]

    def _init_metrics(self):
        self.success_once = np.zeros(self.num_envs, bool)
        self.returns = np.zeros(self.num_envs, np.float32)

    def _reset_metrics(self, env_idx=None):
        idx = np.arange(self.num_envs) if env_idx is None else np.asarray(env_idx)
        self.success_once[idx] = False
        self.returns[idx] = 0.0

    # ---- observation packing ----------------------------------------------
    def _pack(self, per_env):
        imgs = [p[0] for p in per_env]
        states = np.stack([p[1] for p in per_env])
        out = {
            # the canonical PolicyObsSpec keys: anything else is dropped before the policy sees it.
            # main=head, wrist=wrist, extra_view=lower; X1wInputs puts them back in the SFT camera slots.
            "main_images": torch.from_numpy(np.stack([i["head"] for i in imgs])),
            "wrist_images": torch.from_numpy(np.stack([i["wrist"] for i in imgs])),
            "extra_view_images": torch.from_numpy(np.stack([i["lower"] for i in imgs])),
            "states": torch.from_numpy(states),
            "task_descriptions": [s.prompt for s in self.sims],
        }
        return out

    # ---- gym API -----------------------------------------------------------
    def reset(self, *, seed: Optional[Union[int, list]] = None, options: Optional[dict] = None):
        options = dict(options or {})
        env_idx = options.get("env_idx", None)
        idx = range(self.num_envs) if env_idx is None else [int(i) for i in np.asarray(env_idx).reshape(-1)]
        for i in idx:
            self.sims[i].reset()
        self._reset_metrics(None if env_idx is None else idx)
        obs = self._pack([s.observation() for s in self.sims])
        self._last_obs = obs
        return obs, {}

    def step(self, actions, auto_reset: bool = True, render: bool = True):
        a = actions.detach().cpu().numpy() if isinstance(actions, torch.Tensor) else np.asarray(actions)
        rewards = np.zeros(self.num_envs, np.float32)
        terms = np.zeros(self.num_envs, bool)
        truncs = np.zeros(self.num_envs, bool)
        per_info = []
        for i, sim in enumerate(self.sims):
            try:
                if not sim.broken:
                    sim.apply(a[i])
                r, term, trunc, info = sim.reward_and_done()
            except Exception as e:  # noqa: BLE001 - a fall or a diverged solve ends the episode, it is not a crash
                logger.warning(f"x1w env {i}: {type(e).__name__}: {e}")
                r, term, trunc, info = 0.0, False, True, dict(success=False, grasped=sim.grasped,
                                                              elapsed_steps=sim.steps, error=str(e))
            rewards[i], terms[i], truncs[i] = r, term, trunc
            self.returns[i] += r
            self.success_once[i] |= bool(info.get("success"))
            per_info.append(info)
        if self.ignore_terminations:
            terms[:] = False
        if render:
            obs = self._last_obs = self._pack([s.observation() for s in self.sims])
        else:
            obs = self._last_obs
        infos = dict(success=torch.from_numpy(self.success_once.copy()),
                     episode=dict(r=torch.from_numpy(self.returns.copy()),
                                  success_once=torch.from_numpy(self.success_once.copy())),
                     per_env=per_info)
        dones = np.logical_or(terms, truncs)
        if dones.any() and auto_reset and self.auto_reset:
            obs, infos = self._handle_auto_reset(dones, obs, infos)
        return (obs, torch.from_numpy(rewards), torch.from_numpy(terms), torch.from_numpy(truncs), infos)

    def chunk_step(self, chunk_actions):
        """chunk_actions: [num_envs, chunk, 7]. Auto-reset is deferred to the end of the chunk, as in ManiskillEnv."""
        a = chunk_actions.detach().cpu().numpy() if isinstance(chunk_actions, torch.Tensor) else np.asarray(chunk_actions)
        chunk = a.shape[1]
        obs_list, infos_list, rews, terms, truncs = [], [], [], [], []
        for k in range(chunk):
            last = k == chunk - 1
            o, r, te, tr, info = self.step(a[:, k], auto_reset=False,
                                           render=last or not self.skip_intermediate_renders)
            obs_list.append(o); infos_list.append(info); rews.append(r); terms.append(te); truncs.append(tr)
        chunk_rewards = torch.stack(rews, dim=1)
        raw_terms = torch.stack(terms, dim=1)
        raw_truncs = torch.stack(truncs, dim=1)
        past_terms, past_truncs = raw_terms.any(dim=1), raw_truncs.any(dim=1)
        past_dones = torch.logical_or(past_terms, past_truncs)
        if past_dones.any() and self.auto_reset:
            obs_list[-1], infos_list[-1] = self._handle_auto_reset(past_dones.numpy(), obs_list[-1], infos_list[-1])
        chunk_terms = torch.zeros_like(raw_terms); chunk_terms[:, -1] = past_terms
        chunk_truncs = torch.zeros_like(raw_truncs); chunk_truncs[:, -1] = past_truncs
        return obs_list, chunk_rewards, chunk_terms, chunk_truncs, infos_list

    def _handle_auto_reset(self, dones, obs, infos):
        final_obs = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in obs.items()}
        final_info = dict(infos)
        env_idx = np.arange(self.num_envs)[np.asarray(dones)]
        obs, _ = self.reset(options={"env_idx": env_idx})
        infos = dict(infos)
        infos.update(final_observation=final_obs, final_info=final_info,
                     _final_info=torch.from_numpy(np.asarray(dones)), _final_observation=torch.from_numpy(np.asarray(dones)))
        return obs, infos

    def close(self):
        for s in self.sims:
            s.close()

    def sample_action_space(self):
        """Random valid arm targets, for smoke tests."""
        out = np.zeros((self.num_envs, ACTION_DIM), np.float32)
        for i, s in enumerate(self.sims):
            sim = s.ep.sim
            out[i, :6] = np.clip(sim.arm_ref + np.random.normal(0, 0.02, 6), sim.arm_lo, sim.arm_hi)
            out[i, 6] = sim.grip_target
        return out
