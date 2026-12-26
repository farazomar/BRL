"""Gymnasium single-agent wrapper around the pure-NumPy Beyblade physics engine."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Literal

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from beyblade_rl.config import SimConfig
from beyblade_rl.opponents import OpponentPolicy, make_opponent
from beyblade_rl.physics import BeybladePhysics, MatchState, StepEvents

if TYPE_CHECKING:
    from beyblade_rl.renderer import BeybladeRenderer

AgentIndex = Literal[0, 1]
OBS_DIM = 28

_EPS = 1e-9

# Feature-aligned finite bounds (allows slight >1.0 position overshoot on Ring-Out frames).
_OBS_LOW = np.array(
    [
        # Phase & launch timing (6)
        0.0, 0.0, -1.0, -1.0, 0.0, 0.0,
        # Self kinematics & spin (7): pos(2), vel(2), spin(1), r(1), v_rad(1)
        -1.5, -1.5, -1.0, -1.0, 0.0, 0.0, -1.0,
        # Opponent kinematics & spin (6): pos(2), vel(2), spin(1), r(1)
        -1.5, -1.5, -1.0, -1.0, 0.0, 0.0,
        # Relative geometry (5): dpos(2), dvel(2), dist(1)
        -1.5, -1.5, -1.0, -1.0, 0.0,
        # Knockout pocket geometry (4): nearest_pocket_rel(2), my_in_sector, opp_in_sector
        -1.5, -1.5, 0.0, 0.0,
    ],
    dtype=np.float32,
)
_OBS_HIGH = np.array(
    [
        # Phase & launch timing (6)
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
        # Self kinematics & spin (7)
        1.5, 1.5, 1.0, 1.0, 1.0, 1.5, 1.0,
        # Opponent kinematics & spin (6)
        1.5, 1.5, 1.0, 1.0, 1.0, 1.5,
        # Relative geometry (5)
        1.5, 1.5, 1.0, 1.0, 1.5,
        # Knockout pocket geometry (4)
        1.5, 1.5, 1.0, 1.0,
    ],
    dtype=np.float32,
)


def make_observation_space() -> spaces.Box:
    """Return the normalized ego-centric Box observation space (shape=(28,))."""
    return spaces.Box(low=_OBS_LOW.copy(), high=_OBS_HIGH.copy(), dtype=np.float32)


def _angle_diff(a: float, b: float) -> float:
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


def _in_pocket_sector(px: float, py: float, config: SimConfig) -> float:
    stadium = config.stadium
    if not stadium.knockout_pocket_angles or stadium.pocket_half_angle <= 0.0:
        return 0.0
    theta = math.atan2(py, px)
    for pocket_angle in stadium.knockout_pocket_angles:
        if _angle_diff(theta, pocket_angle) <= stadium.pocket_half_angle:
            return 1.0
    return 0.0


def build_observation(
    state: MatchState,
    agent_idx: AgentIndex,
    config: SimConfig,
) -> np.ndarray:
    """Construct a freshly copied ego-centric float32 observation vector."""
    me = state.tops[agent_idx]
    opp = state.tops[1 - agent_idx]
    stadium = config.stadium
    bey = config.beyblade
    lz = config.launch_zones

    radius = stadium.radius
    inv_r = 1.0 / radius
    inv_2r = 0.5 * inv_r
    inv_max_speed = 1.0 / bey.max_speed
    inv_2max_speed = 0.5 * inv_max_speed
    inv_max_spin = 1.0 / bey.max_spin
    max_cursor_spd = max(lz.cursor_speed, lz.cursor_speed_range[1])

    mx, my = float(me.pos[0]), float(me.pos[1])
    mvx, mvy = float(me.vel[0]), float(me.vel[1])
    ox, oy = float(opp.pos[0]), float(opp.pos[1])
    ovx, ovy = float(opp.vel[0]), float(opp.vel[1])

    my_r = math.hypot(mx, my)
    opp_r = math.hypot(ox, oy)
    if my_r > _EPS:
        my_v_rad = (mvx * mx + mvy * my) / my_r
    else:
        my_v_rad = 0.0

    rel_x = ox - mx
    rel_y = oy - my
    rel_vx = ovx - mvx
    rel_vy = ovy - mvy
    rel_dist = math.hypot(rel_x, rel_y)

    if state.phase == 0 and not me.launched:
        cursor_vel = (me.launch_cursor_dir * me.launch_cursor_speed) / max_cursor_spd
    else:
        cursor_vel = 0.0

    launch_rem = 1.0 - (state.launch_elapsed / lz.timeout_seconds) if state.phase == 0 else 0.0
    battle_rem = 1.0 - (state.battle_elapsed / config.max_battle_seconds)

    pocket_dx = 0.0
    pocket_dy = 0.0
    if stadium.knockout_pocket_angles:
        best_dist_sq = math.inf
        for pocket_angle in stadium.knockout_pocket_angles:
            px = radius * math.cos(pocket_angle)
            py = radius * math.sin(pocket_angle)
            dx = px - mx
            dy = py - my
            dist_sq = dx * dx + dy * dy
            if dist_sq < best_dist_sq:
                best_dist_sq = dist_sq
                pocket_dx = dx
                pocket_dy = dy

    obs = np.array(
        [
            float(state.phase),
            1.0 if me.launched else 0.0,
            float(me.launch_cursor),
            cursor_vel,
            launch_rem,
            battle_rem,
            mx * inv_r,
            my * inv_r,
            mvx * inv_max_speed,
            mvy * inv_max_speed,
            me.spin * inv_max_spin,
            my_r * inv_r,
            my_v_rad * inv_max_speed,
            ox * inv_r,
            oy * inv_r,
            ovx * inv_max_speed,
            ovy * inv_max_speed,
            opp.spin * inv_max_spin,
            opp_r * inv_r,
            rel_x * inv_2r,
            rel_y * inv_2r,
            rel_vx * inv_2max_speed,
            rel_vy * inv_2max_speed,
            rel_dist * inv_2r,
            pocket_dx * inv_2r,
            pocket_dy * inv_2r,
            _in_pocket_sector(mx, my, config),
            _in_pocket_sector(ox, oy, config),
        ],
        dtype=np.float32,
    )
    return np.clip(obs, _OBS_LOW, _OBS_HIGH)


def compute_reward(
    state: MatchState,
    events: StepEvents,
    agent_idx: AgentIndex,
    config: SimConfig,
) -> float:
    """Compute anti-exploit reward: one-time launch quality + spin-drain delta + outcome."""
    opp_idx = 1 - agent_idx
    rewards = config.rewards
    shaped = rewards.spin_drain_scale * (events.spin_loss[opp_idx] - events.spin_loss[agent_idx])
    if events.launched_this_step[agent_idx]:
        # Immediate credit for launch timing; the match outcome is hundreds of steps away.
        me = state.tops[agent_idx]
        lz = config.launch_zones
        launch = lz.timeout_result() if me.launch_timed_out else lz.evaluate(me.launch_cursor)
        shaped += rewards.launch_spin_scale * launch.spin_ratio

    if state.done:
        if state.winner == agent_idx:
            terminal = rewards.win
        elif state.winner == opp_idx:
            terminal = rewards.loss
        else:
            terminal = rewards.draw
    else:
        terminal = 0.0

    return float(shaped + terminal)


class BeybladeEnv(gym.Env[np.ndarray, np.ndarray]):
    """Single-agent Gymnasium environment (agent controls Player 1 / index 0)."""

    metadata: dict[str, Any] = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(
        self,
        config: SimConfig | None = None,
        opponent: OpponentPolicy | str = "stationary",
        render_mode: str | None = None,
        launch_only: bool = False,
    ) -> None:
        super().__init__()
        # Ends the episode at the agent's launch, isolating launch timing for training.
        self.launch_only = launch_only
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Unsupported render_mode {render_mode!r}; expected None or one of "
                f"{self.metadata['render_modes']}"
            )
        self.config: SimConfig = config if config is not None else SimConfig()
        self.render_mode = render_mode
        self._opponent: OpponentPolicy = (
            make_opponent(opponent) if isinstance(opponent, str) else opponent
        )

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = make_observation_space()

        self._sim = BeybladePhysics(self.config)
        self._state: MatchState = self._sim.get_state()
        self._events: StepEvents | None = None
        self._renderer: BeybladeRenderer | None = None

    def set_opponent(self, opponent: OpponentPolicy | str) -> None:
        """Swap the opponent policy between curriculum stages or evaluations."""
        self._opponent = make_opponent(opponent) if isinstance(opponent, str) else opponent

    def _build_info(self, state: MatchState, events: StepEvents | None = None) -> dict[str, Any]:
        return {
            "phase": state.phase,
            "battle_elapsed": state.battle_elapsed,
            "spin": state.tops[0].spin,
            "opp_spin": state.tops[1].spin,
            "launch_zone": state.tops[0].launch_zone,
            "opp_launch_zone": state.tops[1].launch_zone,
            "beyblade_collisions": events.beyblade_collisions if events is not None else 0,
            "wall_collisions": events.wall_collisions if events is not None else (0, 0),
            "winner": state.winner,
            "termination_reason": state.termination_reason,
            "is_win": state.done and state.winner == 0,
            "is_loss": state.done and state.winner == 1,
            "is_draw": state.done and state.winner is None,
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        del options

        sim_seed = int(self.np_random.integers(0, 2**31 - 1))
        self._state = self._sim.reset(seed=sim_seed)
        self._events = None
        self._opponent.reset(self.np_random)
        if self._renderer is not None:
            self._renderer.reset_visuals()

        obs = build_observation(self._state, 0, self.config)
        info = self._build_info(self._state)

        if self.render_mode == "human":
            self.render()
        return obs, info

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.asarray(action, dtype=np.float64)
        if act.shape != (3,):
            raise ValueError(f"action must have shape (3,), got {act.shape}")
        if not np.all(np.isfinite(act)):
            raise ValueError(f"action must contain finite values, got {act}")
        act = np.clip(act, -1.0, 1.0)

        opp_action = self._opponent.act(self._state, 1, self.config)
        self._state, events = self._sim.step(act, opp_action)
        self._events = events

        obs = build_observation(self._state, 0, self.config)
        reward = compute_reward(self._state, events, 0, self.config)
        terminated = bool(self._state.terminated) or (
            self.launch_only and self._state.tops[0].launched
        )
        truncated = bool(self._state.truncated)
        info = self._build_info(self._state, events)

        if self.render_mode == "human":
            self.render()
        return obs, reward, terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode is None:
            return None
        if self._renderer is None:
            from beyblade_rl.renderer import BeybladeRenderer

            self._renderer = BeybladeRenderer(self.config)
        return self._renderer.render(self._state, events=self._events, mode=self.render_mode)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


class EnvFactory:
    """Picklable factory callable for spawn-safe SubprocVecEnv workers."""

    def __init__(
        self,
        config: SimConfig | None = None,
        opponent: OpponentPolicy | str = "stationary",
        seed: int | None = None,
        render_mode: str | None = None,
        launch_only: bool = False,
    ) -> None:
        self.launch_only = launch_only
        self.config = config if config is not None else SimConfig()
        self.opponent = opponent
        self.seed = seed
        self.render_mode = render_mode

    def __call__(self) -> BeybladeEnv:
        env = BeybladeEnv(
            config=self.config,
            opponent=self.opponent,
            render_mode=self.render_mode,
            launch_only=self.launch_only,
        )
        if self.seed is not None:
            env.reset(seed=self.seed)
        return env


def make_env_factory(
    config: SimConfig | None = None,
    opponent: OpponentPolicy | str = "stationary",
    seed: int | None = None,
    render_mode: str | None = None,
) -> EnvFactory:
    """Create a picklable BeybladeEnv factory suitable for SubprocVecEnv."""
    return EnvFactory(
        config=config,
        opponent=opponent,
        seed=seed,
        render_mode=render_mode,
    )

