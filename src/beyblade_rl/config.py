"""Frozen configuration dataclasses for the Beyblade RL environment."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

ZoneName = Literal["green", "yellow", "red"]


def _validate_range_01(name: str, value: tuple[float, float]) -> None:
    lo, hi = value
    if not (0.0 < lo <= hi <= 1.0):
        raise ValueError(f"{name} must satisfy 0 < lo <= hi <= 1.0, got {value}")


def _angle_diff(a: float, b: float) -> float:
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


def _lerp_desc(bounds: tuple[float, float], t: float) -> float:
    lo, hi = bounds
    return hi - t * (hi - lo)


@dataclass(frozen=True)
class LaunchResult:
    """Resolved launch parameters for a single top exiting phase 0."""

    zone: ZoneName
    spin_ratio: float
    speed_ratio: float
    angle_jitter: float


@dataclass(frozen=True)
class Stadium:
    """Concave stadium geometry, wall restitution, and knockout pocket layout."""

    radius: float = 1.0
    bowl_stiffness: float = 3.5
    wall_restitution: float = 0.65
    knockout_pocket_angles: tuple[float, ...] = (0.0, math.pi)
    pocket_half_angle: float = math.radians(18.0)
    rim_over_speed: float = 2.8
    spawn_radius: float = 0.55
    spawn_angles: tuple[float, float] = (math.pi, 0.0)

    def __post_init__(self) -> None:
        if self.radius <= 0.0:
            raise ValueError(f"radius must be > 0, got {self.radius}")
        if self.bowl_stiffness <= 0.0:
            raise ValueError(f"bowl_stiffness must be > 0, got {self.bowl_stiffness}")
        if not (0.0 <= self.wall_restitution <= 1.0):
            raise ValueError(
                f"wall_restitution must be in [0, 1], got {self.wall_restitution}"
            )
        if not (0.0 < self.spawn_radius < self.radius):
            raise ValueError(
                f"spawn_radius must be in (0, radius), got {self.spawn_radius} "
                f"for radius {self.radius}"
            )
        if len(self.spawn_angles) != 2:
            raise ValueError(
                f"spawn_angles must have length 2, got {len(self.spawn_angles)}"
            )
        if self.rim_over_speed < 0.0:
            raise ValueError(
                f"rim_over_speed must be >= 0, got {self.rim_over_speed}"
            )

        num_pockets = len(self.knockout_pocket_angles)
        if num_pockets > 0:
            max_half_angle = math.pi / num_pockets
            if not (0.0 <= self.pocket_half_angle < max_half_angle):
                raise ValueError(
                    f"pocket_half_angle must be in [0, {max_half_angle:.4f}) "
                    f"for {num_pockets} pockets, got {self.pocket_half_angle}"
                )
            for i in range(num_pockets):
                for j in range(i + 1, num_pockets):
                    sep = _angle_diff(
                        self.knockout_pocket_angles[i],
                        self.knockout_pocket_angles[j],
                    )
                    if sep <= 2.0 * self.pocket_half_angle:
                        raise ValueError(
                            "knockout pockets overlap: angles "
                            f"{self.knockout_pocket_angles[i]} and "
                            f"{self.knockout_pocket_angles[j]} with half-angle "
                            f"{self.pocket_half_angle}"
                        )
        elif self.pocket_half_angle < 0.0:
            raise ValueError(
                f"pocket_half_angle must be >= 0, got {self.pocket_half_angle}"
            )


@dataclass(frozen=True)
class Beyblade:
    """Shared physical properties for identical Beyblades."""

    mass: float = 1.0
    radius: float = 0.08
    linear_drag: float = 0.25
    max_speed: float = 3.5
    restitution: float = 0.85
    max_steer_force: float = 2.2
    max_spin: float = 100.0
    base_spin_decay: float = 5.5
    linear_spin_decay: float = 0.02
    wall_spin_loss_base: float = 2.0
    wall_spin_loss_speed_coeff: float = 3.0
    collision_spin_loss_base: float = 3.0
    collision_spin_loss_speed_coeff: float = 6.0
    attacker_advantage: float = 0.35
    max_launch_speed: float = 1.35

    def __post_init__(self) -> None:
        if self.mass <= 0.0:
            raise ValueError(f"mass must be > 0, got {self.mass}")
        if self.radius <= 0.0:
            raise ValueError(f"radius must be > 0, got {self.radius}")
        if self.linear_drag < 0.0:
            raise ValueError(f"linear_drag must be >= 0, got {self.linear_drag}")
        if self.max_speed <= 0.0:
            raise ValueError(f"max_speed must be > 0, got {self.max_speed}")
        if not (0.0 <= self.restitution <= 1.0):
            raise ValueError(
                f"restitution must be in [0, 1], got {self.restitution}"
            )
        if self.max_steer_force < 0.0:
            raise ValueError(
                f"max_steer_force must be >= 0, got {self.max_steer_force}"
            )
        if self.max_spin <= 0.0:
            raise ValueError(f"max_spin must be > 0, got {self.max_spin}")
        if self.base_spin_decay <= 0.0:
            raise ValueError(
                f"base_spin_decay must be > 0, got {self.base_spin_decay}"
            )
        if self.linear_spin_decay < 0.0:
            raise ValueError(
                f"linear_spin_decay must be >= 0, got {self.linear_spin_decay}"
            )
        if self.wall_spin_loss_base < 0.0:
            raise ValueError(
                f"wall_spin_loss_base must be >= 0, got {self.wall_spin_loss_base}"
            )
        if self.wall_spin_loss_speed_coeff < 0.0:
            raise ValueError(
                "wall_spin_loss_speed_coeff must be >= 0, "
                f"got {self.wall_spin_loss_speed_coeff}"
            )
        if self.collision_spin_loss_base < 0.0:
            raise ValueError(
                "collision_spin_loss_base must be >= 0, "
                f"got {self.collision_spin_loss_base}"
            )
        if self.collision_spin_loss_speed_coeff < 0.0:
            raise ValueError(
                "collision_spin_loss_speed_coeff must be >= 0, "
                f"got {self.collision_spin_loss_speed_coeff}"
            )
        if not (0.0 <= self.attacker_advantage < 1.0):
            raise ValueError(
                "attacker_advantage must be in [0, 1), "
                f"got {self.attacker_advantage}"
            )
        if self.max_launch_speed <= 0.0:
            raise ValueError(
                f"max_launch_speed must be > 0, got {self.max_launch_speed}"
            )


@dataclass(frozen=True)
class LaunchZones:
    """Launch-timing meter thresholds, payout ranges, and cursor settings."""

    green_max: float = 0.22
    yellow_max: float = 0.58

    green_spin_range: tuple[float, float] = (0.90, 1.00)
    yellow_spin_range: tuple[float, float] = (0.65, 0.89)
    red_spin_range: tuple[float, float] = (0.35, 0.64)

    green_speed_range: tuple[float, float] = (1.00, 1.00)
    yellow_speed_range: tuple[float, float] = (0.75, 0.85)
    red_speed_range: tuple[float, float] = (0.50, 0.65)

    green_angle_jitter: float = 0.03
    yellow_angle_jitter: float = 0.12
    red_angle_jitter: float = 0.30

    timeout_seconds: float = 3.0
    timeout_spin_ratio: float = 0.35
    timeout_speed_ratio: float = 0.50
    timeout_angle_jitter: float = 0.30

    cursor_speed: float = 1.6
    cursor_speed_range: tuple[float, float] = (1.2, 2.2)
    randomize_cursor_start: bool = False
    randomize_cursor_speed: bool = False
    trigger_threshold: float = 0.0

    def __post_init__(self) -> None:
        if not (0.0 < self.green_max < self.yellow_max < 1.0):
            raise ValueError(
                "Thresholds must satisfy 0 < green_max < yellow_max < 1.0, "
                f"got green_max={self.green_max}, yellow_max={self.yellow_max}"
            )

        _validate_range_01("green_spin_range", self.green_spin_range)
        _validate_range_01("yellow_spin_range", self.yellow_spin_range)
        _validate_range_01("red_spin_range", self.red_spin_range)
        _validate_range_01("green_speed_range", self.green_speed_range)
        _validate_range_01("yellow_speed_range", self.yellow_speed_range)
        _validate_range_01("red_speed_range", self.red_speed_range)

        if not (self.green_spin_range[0] > self.yellow_spin_range[1]):
            raise ValueError(
                "green_spin_range min must exceed yellow_spin_range max"
            )
        if not (self.yellow_spin_range[0] > self.red_spin_range[1]):
            raise ValueError(
                "yellow_spin_range min must exceed red_spin_range max"
            )
        if not (
            self.green_speed_range[0]
            >= self.yellow_speed_range[1]
            >= self.yellow_speed_range[0]
            >= self.red_speed_range[1]
        ):
            raise ValueError(
                "Speed ranges must be ordered green >= yellow >= red"
            )

        if self.green_angle_jitter < 0.0:
            raise ValueError(
                f"green_angle_jitter must be >= 0, got {self.green_angle_jitter}"
            )
        if self.yellow_angle_jitter < 0.0:
            raise ValueError(
                f"yellow_angle_jitter must be >= 0, got {self.yellow_angle_jitter}"
            )
        if self.red_angle_jitter < 0.0:
            raise ValueError(
                f"red_angle_jitter must be >= 0, got {self.red_angle_jitter}"
            )

        if self.timeout_seconds <= 0.0:
            raise ValueError(
                f"timeout_seconds must be > 0, got {self.timeout_seconds}"
            )
        if not (0.0 < self.timeout_spin_ratio <= 1.0):
            raise ValueError(
                f"timeout_spin_ratio must be in (0, 1], got {self.timeout_spin_ratio}"
            )
        if not (0.0 < self.timeout_speed_ratio <= 1.0):
            raise ValueError(
                f"timeout_speed_ratio must be in (0, 1], got {self.timeout_speed_ratio}"
            )
        if self.timeout_angle_jitter < 0.0:
            raise ValueError(
                f"timeout_angle_jitter must be >= 0, got {self.timeout_angle_jitter}"
            )

        if self.cursor_speed <= 0.0:
            raise ValueError(f"cursor_speed must be > 0, got {self.cursor_speed}")
        lo_spd, hi_spd = self.cursor_speed_range
        if not (0.0 < lo_spd <= hi_spd):
            raise ValueError(
                "cursor_speed_range must satisfy 0 < lo <= hi, "
                f"got {self.cursor_speed_range}"
            )
        if not (-1.0 <= self.trigger_threshold <= 1.0):
            raise ValueError(
                f"trigger_threshold must be in [-1, 1], got {self.trigger_threshold}"
            )

    def classify(self, cursor: float) -> ZoneName:
        """Return the launch zone name for a cursor position in [-1, 1]."""
        if not math.isfinite(cursor):
            raise ValueError(f"cursor must be finite, got {cursor}")
        pos = min(abs(float(cursor)), 1.0)
        if pos <= self.green_max:
            return "green"
        if pos <= self.yellow_max:
            return "yellow"
        return "red"

    def evaluate(self, cursor: float) -> LaunchResult:
        """Evaluate spin ratio, speed ratio, and angle jitter for a cursor value.

        Values are linearly interpolated within the matched zone so |cursor| = 0
        yields the top of Green and |cursor| = 1 yields the bottom of Red.
        """
        if not math.isfinite(cursor):
            raise ValueError(f"cursor must be finite, got {cursor}")
        pos = min(abs(float(cursor)), 1.0)
        if pos <= self.green_max:
            t = pos / self.green_max
            return LaunchResult(
                zone="green",
                spin_ratio=_lerp_desc(self.green_spin_range, t),
                speed_ratio=_lerp_desc(self.green_speed_range, t),
                angle_jitter=self.green_angle_jitter,
            )
        if pos <= self.yellow_max:
            t = (pos - self.green_max) / (self.yellow_max - self.green_max)
            return LaunchResult(
                zone="yellow",
                spin_ratio=_lerp_desc(self.yellow_spin_range, t),
                speed_ratio=_lerp_desc(self.yellow_speed_range, t),
                angle_jitter=self.yellow_angle_jitter,
            )
        t = (pos - self.yellow_max) / (1.0 - self.yellow_max)
        return LaunchResult(
            zone="red",
            spin_ratio=_lerp_desc(self.red_spin_range, t),
            speed_ratio=_lerp_desc(self.red_speed_range, t),
            angle_jitter=self.red_angle_jitter,
        )

    def timeout_result(self) -> LaunchResult:
        """Return the forced weak Red launch result when the launch timer expires."""
        return LaunchResult(
            zone="red",
            spin_ratio=self.timeout_spin_ratio,
            speed_ratio=self.timeout_speed_ratio,
            angle_jitter=self.timeout_angle_jitter,
        )


@dataclass(frozen=True)
class Rewards:
    """Anti-exploit terminal and spin-drain delta shaping rewards."""

    win: float = 10.0
    loss: float = -10.0
    draw: float = -2.0
    spin_drain_scale: float = 0.05
    launch_spin_scale: float = 2.0

    def __post_init__(self) -> None:
        if self.win <= 0.0:
            raise ValueError(f"win reward must be > 0, got {self.win}")
        if self.loss >= 0.0:
            raise ValueError(f"loss reward must be < 0, got {self.loss}")
        if self.draw > 0.0:
            raise ValueError(f"draw reward must be <= 0, got {self.draw}")
        if self.spin_drain_scale < 0.0:
            raise ValueError(
                f"spin_drain_scale must be >= 0, got {self.spin_drain_scale}"
            )
        if self.launch_spin_scale < 0.0:
            raise ValueError(
                f"launch_spin_scale must be >= 0, got {self.launch_spin_scale}"
            )


@dataclass(frozen=True)
class SimConfig:
    """Top-level immutable simulation configuration."""

    stadium: Stadium = field(default_factory=Stadium)
    beyblade: Beyblade = field(default_factory=Beyblade)
    launch_zones: LaunchZones = field(default_factory=LaunchZones)
    rewards: Rewards = field(default_factory=Rewards)
    dt: float = 1.0 / 120.0
    substeps_per_step: int = 2
    max_battle_seconds: float = 25.0

    def __post_init__(self) -> None:
        if self.dt <= 0.0:
            raise ValueError(f"dt must be > 0, got {self.dt}")
        if self.substeps_per_step < 1:
            raise ValueError(
                f"substeps_per_step must be >= 1, got {self.substeps_per_step}"
            )
        if self.max_battle_seconds <= 0.0:
            raise ValueError(
                f"max_battle_seconds must be > 0, got {self.max_battle_seconds}"
            )
        if self.beyblade.radius >= self.stadium.radius:
            raise ValueError(
                f"beyblade.radius ({self.beyblade.radius}) must be < "
                f"stadium.radius ({self.stadium.radius})"
            )
        if self.stadium.spawn_radius + self.beyblade.radius >= self.stadium.radius:
            raise ValueError(
                f"spawn_radius ({self.stadium.spawn_radius}) + beyblade.radius "
                f"({self.beyblade.radius}) must be < stadium.radius "
                f"({self.stadium.radius})"
            )

    @property
    def step_dt(self) -> float:
        """Elapsed simulation time per high-level environment step."""
        return self.dt * self.substeps_per_step

    @property
    def max_launch_steps(self) -> int:
        """Maximum environment steps allowed before forcing a timeout launch."""
        return math.ceil(self.launch_zones.timeout_seconds / self.step_dt)

    @property
    def max_battle_steps(self) -> int:
        """Maximum environment steps allowed during the battle phase."""
        return math.ceil(self.max_battle_seconds / self.step_dt)
