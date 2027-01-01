"""Deterministic pure-NumPy 2D physics engine for Beyblade RL."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from beyblade_rl.builds import NEUTRAL_BUILD, Build
from beyblade_rl.config import LaunchResult, SimConfig, ZoneName

Phase = Literal[0, 1]
Winner = Literal[0, 1] | None

_EPS = 1e-9
_TIME_EPS = 1e-12


def _shortest_angle_diff(a: float, b: float) -> float:
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


def normalize_steer(steer: np.ndarray) -> np.ndarray:
    """Validate a 2D steering vector and clamp its Euclidean norm to <= 1.0."""
    arr = np.asarray(steer, dtype=np.float64)
    if arr.shape != (2,):
        raise ValueError(f"steer must have shape (2,), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"steer must contain finite values, got {arr}")
    norm = float(np.hypot(arr[0], arr[1]))
    if norm > 1.0:
        return arr / norm
    return arr.copy()


def _parse_action(action: np.ndarray | tuple[float, float, float] | list[float]) -> np.ndarray:
    arr = np.asarray(action, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"action must have shape (3,), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"action must contain finite values, got {arr}")
    return arr


@dataclass(frozen=True)
class TopState:
    """Read-only snapshot of a single Beyblade's state."""

    pos: np.ndarray
    vel: np.ndarray
    spin: float
    steer_force: np.ndarray
    bowl_force: np.ndarray
    launch_cursor: float
    launch_cursor_dir: float
    launch_cursor_speed: float
    launched: bool
    launch_zone: ZoneName | None
    launch_timed_out: bool
    ring_out: bool


@dataclass(frozen=True)
class MatchState:
    """Read-only snapshot of the full match state."""

    phase: Phase
    tops: tuple[TopState, TopState]
    launch_elapsed: float
    battle_elapsed: float
    step_count: int
    battle_steps: int
    terminated: bool
    truncated: bool
    winner: Winner
    termination_reason: str | None
    builds: tuple[Build, Build] = (NEUTRAL_BUILD, NEUTRAL_BUILD)

    @property
    def done(self) -> bool:
        """True when the match has terminated or been truncated."""
        return self.terminated or self.truncated


@dataclass(frozen=True)
class StepEvents:
    """Telemetry emitted by a single physics step."""

    spin_loss: tuple[float, float]
    beyblade_collisions: int
    wall_collisions: tuple[int, int]
    launched_this_step: tuple[bool, bool]
    entered_battle: bool


class BeybladePhysics:
    """Pure-NumPy 2-phase Beyblade stadium physics simulation."""

    def __init__(
        self,
        config: SimConfig | None = None,
        builds: tuple[Build, Build] = (NEUTRAL_BUILD, NEUTRAL_BUILD),
    ) -> None:
        self.config: SimConfig = config if config is not None else SimConfig()
        self._set_builds(builds)
        self._rng: np.random.Generator = np.random.default_rng()

        self._phase: Phase = 0
        self._pos = np.zeros((2, 2), dtype=np.float64)
        self._vel = np.zeros((2, 2), dtype=np.float64)
        self._spin = np.zeros(2, dtype=np.float64)
        self._steer_force = np.zeros((2, 2), dtype=np.float64)
        self._bowl_force = np.zeros((2, 2), dtype=np.float64)

        self._launch_cursor = np.zeros(2, dtype=np.float64)
        self._launch_cursor_dir = np.ones(2, dtype=np.float64)
        self._launch_cursor_speed = np.zeros(2, dtype=np.float64)
        self._launched: list[bool] = [False, False]
        self._launch_results: list[LaunchResult | None] = [None, None]
        self._launch_timed_out: list[bool] = [False, False]
        self._ring_out: list[bool] = [False, False]

        self._launch_elapsed: float = 0.0
        self._battle_elapsed: float = 0.0
        self._step_count: int = 0
        self._battle_steps: int = 0
        self._terminated: bool = False
        self._truncated: bool = False
        self._winner: Winner = None
        self._termination_reason: str | None = None

        self.reset(seed=None)

    @property
    def builds(self) -> tuple[Build, Build]:
        """Each player's build for the current match."""
        return self._builds

    def _set_builds(self, builds: tuple[Build, Build]) -> None:
        if len(builds) != 2:
            raise ValueError(f"builds must hold one build per player, got {len(builds)}")
        self._builds = (builds[0], builds[1])
        self._traits = (builds[0].traits(), builds[1].traits())

    def reset(
        self, seed: int | None = None, builds: tuple[Build, Build] | None = None
    ) -> MatchState:
        """Reset the match to phase 0, optionally with new builds, and return a snapshot."""
        if builds is not None:
            self._set_builds(builds)
        self._rng = np.random.default_rng(seed)

        stadium = self.config.stadium
        lz = self.config.launch_zones

        self._phase = 0
        self._launch_elapsed = 0.0
        self._battle_elapsed = 0.0
        self._step_count = 0
        self._battle_steps = 0
        self._terminated = False
        self._truncated = False
        self._winner = None
        self._termination_reason = None

        for i in range(2):
            angle = stadium.spawn_angles[i]
            self._pos[i, 0] = stadium.spawn_radius * math.cos(angle)
            self._pos[i, 1] = stadium.spawn_radius * math.sin(angle)
            self._vel[i, 0] = 0.0
            self._vel[i, 1] = 0.0
            self._spin[i] = 0.0
            self._steer_force[i, 0] = 0.0
            self._steer_force[i, 1] = 0.0
            self._bowl_force[i, 0] = -stadium.bowl_stiffness * self._pos[i, 0]
            self._bowl_force[i, 1] = -stadium.bowl_stiffness * self._pos[i, 1]

            if lz.randomize_cursor_start:
                self._launch_cursor[i] = float(self._rng.uniform(-1.0, 1.0))
                self._launch_cursor_dir[i] = -1.0 if float(self._rng.random()) < 0.5 else 1.0
            else:
                self._launch_cursor[i] = -1.0
                self._launch_cursor_dir[i] = 1.0

            if lz.randomize_cursor_speed:
                lo_spd, hi_spd = lz.cursor_speed_range
                self._launch_cursor_speed[i] = float(self._rng.uniform(lo_spd, hi_spd))
            else:
                self._launch_cursor_speed[i] = lz.cursor_speed

            self._launched[i] = False
            self._launch_results[i] = None
            self._launch_timed_out[i] = False
            self._ring_out[i] = False

        return self.get_state()

    def get_state(self) -> MatchState:
        """Return a snapshot of the match with freshly copied NumPy arrays."""
        top_states = tuple(
            TopState(
                pos=self._pos[i].copy(),
                vel=self._vel[i].copy(),
                spin=float(self._spin[i]),
                steer_force=self._steer_force[i].copy(),
                bowl_force=self._bowl_force[i].copy(),
                launch_cursor=float(self._launch_cursor[i]),
                launch_cursor_dir=float(self._launch_cursor_dir[i]),
                launch_cursor_speed=float(self._launch_cursor_speed[i]),
                launched=self._launched[i],
                launch_zone=(
                    self._launch_results[i].zone
                    if self._launch_results[i] is not None
                    else None
                ),
                launch_timed_out=self._launch_timed_out[i],
                ring_out=self._ring_out[i],
            )
            for i in range(2)
        )
        return MatchState(
            phase=self._phase,
            tops=(top_states[0], top_states[1]),
            launch_elapsed=self._launch_elapsed,
            battle_elapsed=self._battle_elapsed,
            step_count=self._step_count,
            battle_steps=self._battle_steps,
            terminated=self._terminated,
            truncated=self._truncated,
            winner=self._winner,
            termination_reason=self._termination_reason,
            builds=self._builds,
        )

    def is_in_knockout_pocket(self, angle: float) -> bool:
        """Return True if the polar angle lies within any knockout pocket."""
        stadium = self.config.stadium
        for pocket_angle in stadium.knockout_pocket_angles:
            if _shortest_angle_diff(angle, pocket_angle) <= stadium.pocket_half_angle:
                return True
        return False

    def step(
        self,
        action_0: np.ndarray | tuple[float, float, float] | list[float],
        action_1: np.ndarray | tuple[float, float, float] | list[float],
    ) -> tuple[MatchState, StepEvents]:
        """Advance the simulation by one high-level step (`substeps_per_step * dt`)."""
        act_0 = _parse_action(action_0)
        act_1 = _parse_action(action_1)

        if self._terminated or self._truncated:
            return (
                self.get_state(),
                StepEvents(
                    spin_loss=(0.0, 0.0),
                    beyblade_collisions=0,
                    wall_collisions=(0, 0),
                    launched_this_step=(False, False),
                    entered_battle=False,
                ),
            )

        if self._phase == 0:
            events = self._step_launch(act_0, act_1)
        else:
            events = self._step_battle(act_0, act_1)

        self._step_count += 1
        return self.get_state(), events

    def _step_launch(self, act_0: np.ndarray, act_1: np.ndarray) -> StepEvents:
        actions = (act_0, act_1)
        lz = self.config.launch_zones
        launched_this_step = [False, False]

        for i in range(2):
            if not self._launched[i] and actions[i][2] > lz.trigger_threshold:
                self._launch_results[i] = lz.evaluate(float(self._launch_cursor[i]))
                self._launched[i] = True
                launched_this_step[i] = True

        if not (self._launched[0] and self._launched[1]):
            dt = self.config.dt
            for _ in range(self.config.substeps_per_step):
                self._launch_elapsed += dt
                for i in range(2):
                    if not self._launched[i]:
                        self._advance_cursor(i, dt)
                if self._launch_elapsed >= lz.timeout_seconds - _TIME_EPS:
                    timeout_res = lz.timeout_result()
                    for i in range(2):
                        if not self._launched[i]:
                            self._launch_results[i] = timeout_res
                            self._launched[i] = True
                            self._launch_timed_out[i] = True
                            launched_this_step[i] = True
                    break

        entered_battle = False
        if self._launched[0] and self._launched[1]:
            self._enter_battle()
            entered_battle = True

        return StepEvents(
            spin_loss=(0.0, 0.0),
            beyblade_collisions=0,
            wall_collisions=(0, 0),
            launched_this_step=(launched_this_step[0], launched_this_step[1]),
            entered_battle=entered_battle,
        )

    def _advance_cursor(self, idx: int, dt: float) -> None:
        c = float(self._launch_cursor[idx]) + float(
            self._launch_cursor_dir[idx] * self._launch_cursor_speed[idx] * dt
        )
        d = float(self._launch_cursor_dir[idx])
        while c > 1.0 or c < -1.0:
            if c > 1.0:
                c = 2.0 - c
                d = -d
            elif c < -1.0:
                c = -2.0 - c
                d = -d
        self._launch_cursor[idx] = c
        self._launch_cursor_dir[idx] = d

    def _enter_battle(self) -> None:
        stadium = self.config.stadium
        bey = self.config.beyblade
        self._phase = 1

        for i in range(2):
            res = self._launch_results[i]
            assert res is not None
            self._spin[i] = bey.max_spin * res.spin_ratio

            theta = stadium.spawn_angles[i]
            jitter = float(self._rng.uniform(-res.angle_jitter, res.angle_jitter))
            traits = self._traits[i]
            launch_angle = theta + math.pi * 0.5 + traits.pattern.launch_angle + jitter
            launch_speed = bey.max_launch_speed * traits.launch_speed * res.speed_ratio
            self._vel[i, 0] = math.cos(launch_angle) * launch_speed
            self._vel[i, 1] = math.sin(launch_angle) * launch_speed

            self._bowl_force[i, 0] = -stadium.bowl_stiffness * self._pos[i, 0]
            self._bowl_force[i, 1] = -stadium.bowl_stiffness * self._pos[i, 1]
            self._steer_force[i, 0] = 0.0
            self._steer_force[i, 1] = 0.0

    def _apply_spin_loss(self, idx: int, drop: float, spin_loss: list[float]) -> None:
        if drop <= 0.0:
            return
        prev = float(self._spin[idx])
        updated = max(0.0, prev - drop)
        self._spin[idx] = updated
        spin_loss[idx] += prev - updated

    def _clamp_speed(self, idx: int) -> None:
        max_speed = self.config.beyblade.max_speed
        vx = float(self._vel[idx, 0])
        vy = float(self._vel[idx, 1])
        speed = math.hypot(vx, vy)
        if speed > max_speed:
            scale = max_speed / speed
            self._vel[idx, 0] = vx * scale
            self._vel[idx, 1] = vy * scale

    def _step_battle(self, act_0: np.ndarray, act_1: np.ndarray) -> StepEvents:
        stadium = self.config.stadium
        bey = self.config.beyblade
        dt = self.config.dt
        traits = self._traits
        masses = (bey.mass * traits[0].mass, bey.mass * traits[1].mass)
        # Equals mass / 2 for equal tops.
        reduced_mass = masses[0] * masses[1] / (masses[0] + masses[1])
        min_dist = 2.0 * bey.radius

        # Spin is strictly read-only after launch; action[2] is ignored in battle.
        steers = (normalize_steer(act_0[:2]), normalize_steer(act_1[:2]))

        spin_loss = [0.0, 0.0]
        beyblade_collisions = 0
        wall_collisions = [0, 0]

        for _ in range(self.config.substeps_per_step):
            # 1-3. Forces, semi-implicit Euler integration, and passive spin decay.
            for i in range(2):
                pattern = traits[i].pattern
                # The bowl and pattern act like gravity: a heavier build falls in just as fast.
                stiffness = stadium.bowl_stiffness + pattern.center_pull
                f_bowl = -stiffness * traits[i].mass * self._pos[i]
                f_steer = steers[i] * (bey.max_steer_force * traits[i].steer_force)
                f_drag = -(bey.linear_drag + pattern.grip * traits[i].mass) * self._vel[i]
                swirl = pattern.swirl * traits[i].mass * float(self._spin[i]) / bey.max_spin
                f_swirl = swirl * np.array([-self._pos[i, 1], self._pos[i, 0]])

                self._bowl_force[i] = f_bowl
                self._steer_force[i] = f_steer

                self._vel[i] += (f_bowl + f_steer + f_drag + f_swirl) * (1.0 / masses[i] * dt)
                self._clamp_speed(i)
                self._pos[i] += self._vel[i] * dt

                decay = (bey.base_spin_decay + bey.linear_spin_decay * float(self._spin[i])) * dt
                decay *= traits[i].spin_decay
                self._apply_spin_loss(i, decay, spin_loss)

            # 4. Beyblade-vs-Beyblade collision.
            delta = self._pos[1] - self._pos[0]
            dist = math.hypot(float(delta[0]), float(delta[1]))
            if dist < min_dist:
                if dist > _EPS:
                    nx = float(delta[0]) / dist
                    ny = float(delta[1]) / dist
                else:
                    nx, ny = 1.0, 0.0
                normal = np.array([nx, ny], dtype=np.float64)

                overlap = min_dist - dist
                self._pos[0] -= 0.5 * overlap * normal
                self._pos[1] += 0.5 * overlap * normal

                rel_vel_n = float(np.dot(self._vel[1] - self._vel[0], normal))
                if rel_vel_n < 0.0:
                    closing_speed = -rel_vel_n
                    approach_0 = max(0.0, float(np.dot(self._vel[0], normal)))
                    approach_1 = max(0.0, float(np.dot(self._vel[1], -normal)))
                    bias = (approach_0 - approach_1) / (approach_0 + approach_1 + _EPS)

                    impulse = reduced_mass * (1.0 + bey.restitution) * closing_speed
                    self._vel[0] -= impulse * (1.0 / masses[0]) * normal
                    self._vel[1] += impulse * (1.0 / masses[1]) * normal
                    self._clamp_speed(0)
                    self._clamp_speed(1)

                    base_drop = (
                        bey.collision_spin_loss_base
                        + bey.collision_spin_loss_speed_coeff * closing_speed
                    )
                    drop_0 = base_drop * (1.0 - bey.attacker_advantage * bias)
                    drop_1 = base_drop * (1.0 + bey.attacker_advantage * bias)
                    drop_0 *= traits[1].damage_dealt * traits[0].damage_taken
                    drop_1 *= traits[0].damage_dealt * traits[1].damage_taken
                    self._apply_spin_loss(0, drop_0, spin_loss)
                    self._apply_spin_loss(1, drop_1, spin_loss)
                    beyblade_collisions += 1

            # 5. Stadium rim / knockout pocket checks.
            for i in range(2):
                px = float(self._pos[i, 0])
                py = float(self._pos[i, 1])
                r = math.hypot(px, py)
                theta = math.atan2(py, px)
                if self.is_in_knockout_pocket(theta):
                    if r >= stadium.radius:
                        self._ring_out[i] = True
                elif r + bey.radius >= stadium.radius:
                    nx = px / r
                    ny = py / r
                    n_out = np.array([nx, ny], dtype=np.float64)
                    v_rad = float(np.dot(self._vel[i], n_out))
                    if stadium.rim_over_speed > 0.0 and v_rad > stadium.rim_over_speed:
                        self._ring_out[i] = True
                    else:
                        clamp_r = stadium.radius - bey.radius
                        self._pos[i, 0] = nx * clamp_r
                        self._pos[i, 1] = ny * clamp_r
                        if v_rad > 0.0:
                            self._vel[i] -= (1.0 + stadium.wall_restitution) * v_rad * n_out
                            wall_drop = (
                                bey.wall_spin_loss_base
                                + bey.wall_spin_loss_speed_coeff * v_rad
                            )
                            wall_drop *= traits[i].damage_taken
                            self._apply_spin_loss(i, wall_drop, spin_loss)
                            wall_collisions[i] += 1

            # 6. Elapsed time and win conditions.
            self._battle_elapsed += dt
            lost_0 = self._ring_out[0] or self._spin[0] <= 0.0
            lost_1 = self._ring_out[1] or self._spin[1] <= 0.0

            if lost_0 and lost_1:
                self._terminated = True
                self._winner = None
                if self._ring_out[0] and self._ring_out[1]:
                    self._termination_reason = "double_ring_out"
                elif not self._ring_out[0] and not self._ring_out[1]:
                    self._termination_reason = "double_spin_out"
                else:
                    self._termination_reason = "double_ko"
                break
            if lost_0:
                self._terminated = True
                self._winner = 1
                self._termination_reason = "ring_out" if self._ring_out[0] else "spin_out"
                break
            if lost_1:
                self._terminated = True
                self._winner = 0
                self._termination_reason = "ring_out" if self._ring_out[1] else "spin_out"
                break

        self._battle_steps += 1
        if not self._terminated and (
            self._battle_steps >= self.config.max_battle_steps
            or self._battle_elapsed >= self.config.max_battle_seconds - _TIME_EPS
        ):
            self._truncated = True
            self._winner = None
            self._termination_reason = "time_limit"

        return StepEvents(
            spin_loss=(spin_loss[0], spin_loss[1]),
            beyblade_collisions=beyblade_collisions,
            wall_collisions=(wall_collisions[0], wall_collisions[1]),
            launched_this_step=(False, False),
            entered_battle=False,
        )
