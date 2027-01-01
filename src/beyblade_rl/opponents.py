"""Scripted curriculum opponent policies for Beyblade RL."""

from __future__ import annotations

import math
from typing import Literal, Protocol, runtime_checkable

import numpy as np

from beyblade_rl.config import SimConfig
from beyblade_rl.physics import MatchState

AgentIndex = Literal[0, 1]
SCRIPTED_OPPONENTS = ("stationary", "chaser", "rim_avoider")
# The first two launch as soon as they may, which is usually Yellow. These copies wait for Green.
GREEN_OPPONENTS = ("green_stationary", "green_chaser")
_GREEN_THRESHOLD = 0.18
_EPS = 1e-9


def _unit_vec(x: float, y: float) -> tuple[float, float]:
    norm = math.hypot(x, y)
    if norm <= _EPS:
        return 0.0, 0.0
    return x / norm, y / norm


def _angle_diff(a: float, b: float) -> float:
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


def _in_pocket_sector(pos_x: float, pos_y: float, config: SimConfig) -> bool:
    stadium = config.stadium
    if not stadium.knockout_pocket_angles or stadium.pocket_half_angle <= 0.0:
        return False
    theta = math.atan2(pos_y, pos_x)
    for pocket_angle in stadium.knockout_pocket_angles:
        if _angle_diff(theta, pocket_angle) <= stadium.pocket_half_angle:
            return True
    return False


def _nearest_pocket_pos(pos_x: float, pos_y: float, config: SimConfig) -> tuple[float, float] | None:
    stadium = config.stadium
    if not stadium.knockout_pocket_angles:
        return None
    best_dist_sq = math.inf
    best_pt: tuple[float, float] | None = None
    for pocket_angle in stadium.knockout_pocket_angles:
        px = stadium.radius * math.cos(pocket_angle)
        py = stadium.radius * math.sin(pocket_angle)
        dx = px - pos_x
        dy = py - pos_y
        dist_sq = dx * dx + dy * dy
        if dist_sq < best_dist_sq:
            best_dist_sq = dist_sq
            best_pt = (px, py)
    return best_pt


@runtime_checkable
class OpponentPolicy(Protocol):
    """Interface for picklable scripted or learned Beyblade policies."""

    def reset(self, rng: np.random.Generator | None = None) -> None:
        """Reset any per-episode policy state."""
        ...

    def act(
        self,
        state: MatchState,
        agent_idx: AgentIndex,
        config: SimConfig,
    ) -> np.ndarray:
        """Return a freshly allocated (3,) float64 action in [-1.0, 1.0]."""
        ...


class StationaryBot:
    """Launches in Yellow/Green and applies zero steering during battle."""

    def __init__(self, launch_threshold: float = 0.45) -> None:
        if not (0.0 < launch_threshold <= 1.0):
            raise ValueError(f"launch_threshold must be in (0, 1], got {launch_threshold}")
        self.launch_threshold = float(launch_threshold)

    def reset(self, rng: np.random.Generator | None = None) -> None:
        del rng

    def act(
        self,
        state: MatchState,
        agent_idx: AgentIndex,
        config: SimConfig,
    ) -> np.ndarray:
        del config
        me = state.tops[agent_idx]
        if state.phase == 0:
            trigger = (
                1.0
                if (not me.launched and abs(me.launch_cursor) <= self.launch_threshold)
                else -1.0
            )
            return np.array([0.0, 0.0, trigger], dtype=np.float64)
        return np.array([0.0, 0.0, 0.0], dtype=np.float64)


class ChaserBot:
    """Launches near Green and steers directly toward predicted opponent position."""

    def __init__(self, launch_threshold: float = 0.25, lead_time: float = 0.12) -> None:
        if not (0.0 < launch_threshold <= 1.0):
            raise ValueError(f"launch_threshold must be in (0, 1], got {launch_threshold}")
        if lead_time < 0.0:
            raise ValueError(f"lead_time must be >= 0, got {lead_time}")
        self.launch_threshold = float(launch_threshold)
        self.lead_time = float(lead_time)

    def reset(self, rng: np.random.Generator | None = None) -> None:
        del rng

    def act(
        self,
        state: MatchState,
        agent_idx: AgentIndex,
        config: SimConfig,
    ) -> np.ndarray:
        del config
        me = state.tops[agent_idx]
        opp = state.tops[1 - agent_idx]
        if state.phase == 0:
            trigger = (
                1.0
                if (not me.launched and abs(me.launch_cursor) <= self.launch_threshold)
                else -1.0
            )
            return np.array([0.0, 0.0, trigger], dtype=np.float64)

        tx = float(opp.pos[0]) + self.lead_time * float(opp.vel[0]) - float(me.pos[0])
        ty = float(opp.pos[1]) + self.lead_time * float(opp.vel[1]) - float(me.pos[1])
        ux, uy = _unit_vec(tx, ty)
        return np.array([ux, uy, 0.0], dtype=np.float64)


class RimAvoiderBot:
    """Launches in Green, avoids rim/KO pockets, and curves attacks toward the opponent."""

    def __init__(
        self,
        launch_threshold: float = _GREEN_THRESHOLD,
        safe_radius_ratio: float = 0.68,
        lead_time: float = 0.14,
    ) -> None:
        if not (0.0 < launch_threshold <= 1.0):
            raise ValueError(f"launch_threshold must be in (0, 1], got {launch_threshold}")
        if not (0.1 < safe_radius_ratio < 1.0):
            raise ValueError(
                f"safe_radius_ratio must be in (0.1, 1.0), got {safe_radius_ratio}"
            )
        if lead_time < 0.0:
            raise ValueError(f"lead_time must be >= 0, got {lead_time}")
        self.launch_threshold = float(launch_threshold)
        self.safe_radius_ratio = float(safe_radius_ratio)
        self.lead_time = float(lead_time)

    def reset(self, rng: np.random.Generator | None = None) -> None:
        del rng

    def act(
        self,
        state: MatchState,
        agent_idx: AgentIndex,
        config: SimConfig,
    ) -> np.ndarray:
        me = state.tops[agent_idx]
        opp = state.tops[1 - agent_idx]
        if state.phase == 0:
            trigger = (
                1.0
                if (not me.launched and abs(me.launch_cursor) <= self.launch_threshold)
                else -1.0
            )
            return np.array([0.0, 0.0, trigger], dtype=np.float64)

        mx, my = float(me.pos[0]), float(me.pos[1])
        mvx, mvy = float(me.vel[0]), float(me.vel[1])
        r = math.hypot(mx, my)
        radius = config.stadium.radius
        safe_r = radius * self.safe_radius_ratio

        # Outward radial velocity indicates risk of crossing a pocket or rim.
        if r > _EPS:
            nx, ny = mx / r, my / r
            v_rad = mvx * nx + mvy * ny
        else:
            nx, ny, v_rad = 0.0, 0.0, 0.0

        in_pocket_danger = _in_pocket_sector(mx, my, config) and r > radius * 0.50 and v_rad > 0.0
        near_rim = r > safe_r or (r > radius * 0.55 and v_rad > 1.2)

        if in_pocket_danger or near_rim:
            # Steer strongly inward toward center, with slight escape away from the pocket line.
            in_x, in_y = -nx, -ny
            if in_pocket_danger:
                # Choose tangential component that points closer to the opponent.
                ox, oy = float(opp.pos[0]) - mx, float(opp.pos[1]) - my
                tx, ty = -ny, nx
                if tx * ox + ty * oy < 0.0:
                    tx, ty = -tx, -ty
                ux, uy = _unit_vec(0.85 * in_x + 0.52 * tx, 0.85 * in_y + 0.52 * ty)
            else:
                ux, uy = _unit_vec(in_x, in_y)
            return np.array([ux, uy, 0.0], dtype=np.float64)

        # Attack: intercept predicted opponent position with a mild curve toward the nearest KO pocket.
        ox = float(opp.pos[0]) + self.lead_time * float(opp.vel[0])
        oy = float(opp.pos[1]) + self.lead_time * float(opp.vel[1])
        to_ox, to_oy = _unit_vec(ox - mx, oy - my)

        pocket = _nearest_pocket_pos(ox, oy, config)
        if pocket is not None:
            px, py = pocket
            to_px, to_py = _unit_vec(px - ox, py - oy)
            # Approach slightly from the opposite side of the pocket so hits knock toward KO.
            blend_x = 0.78 * to_ox + 0.22 * to_px
            blend_y = 0.78 * to_oy + 0.22 * to_py
        else:
            tx, ty = -to_oy, to_ox
            blend_x = 0.80 * to_ox + 0.20 * tx
            blend_y = 0.80 * to_oy + 0.20 * ty

        ux, uy = _unit_vec(blend_x, blend_y)
        return np.array([ux, uy, 0.0], dtype=np.float64)


class MixedBot:
    """Plays one scripted bot per episode, drawn uniformly at each reset."""

    def __init__(self) -> None:
        self._bots: tuple[OpponentPolicy, ...] = tuple(
            make_opponent(name) for name in SCRIPTED_OPPONENTS
        )
        self._active: OpponentPolicy = self._bots[0]

    def reset(self, rng: np.random.Generator | None = None) -> None:
        rng = rng if rng is not None else np.random.default_rng()
        self._active = self._bots[int(rng.integers(len(self._bots)))]
        self._active.reset(rng)

    def act(
        self,
        state: MatchState,
        agent_idx: AgentIndex,
        config: SimConfig,
    ) -> np.ndarray:
        return self._active.act(state, agent_idx, config)


def make_opponent(name: str) -> OpponentPolicy:
    """Instantiate a built-in curriculum opponent by name."""
    key = name.strip().lower()
    if key in ("stationary", "stationarybot", "idle"):
        return StationaryBot()
    if key in ("chaser", "chaserbot"):
        return ChaserBot()
    if key in ("rim_avoider", "rimavoider", "rimavoiderbot"):
        return RimAvoiderBot()
    if key == "green_stationary":
        return StationaryBot(_GREEN_THRESHOLD)
    if key == "green_chaser":
        return ChaserBot(_GREEN_THRESHOLD)
    if key == "mixed":
        return MixedBot()
    raise ValueError(
        f"Unknown opponent {name!r}; expected one of "
        f"{', '.join((*SCRIPTED_OPPONENTS, *GREEN_OPPONENTS, 'mixed'))}"
    )
