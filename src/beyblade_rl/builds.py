"""Beyblade builds: ATK / DEF / STA points and the physical traits they produce."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

PatternName = Literal["free", "rush", "anchor", "orbit"]

STAT_MIN = 1
STAT_MAX = 9
STAT_NEUTRAL = 5
BUILD_POINTS = 15
PATTERN_STAT = 8  # Two stats this high exceed BUILD_POINTS, so a pattern is never ambiguous.


@dataclass(frozen=True)
class Pattern:
    """How a top moves by itself, before steering."""

    launch_angle: float  # Radians inward from the rim tangent at launch
    swirl: float = 0.0  # Sideways acceleration per unit radius at full spin
    center_pull: float = 0.0  # Extra bowl stiffness
    grip: float = 0.0  # Extra drag, so the top settles instead of swinging


PATTERNS: dict[PatternName, Pattern] = {
    "free": Pattern(launch_angle=0.25),
    "rush": Pattern(launch_angle=0.7, swirl=0.6),
    "anchor": Pattern(launch_angle=0.25, center_pull=0.8, grip=0.5),
    "orbit": Pattern(launch_angle=0.1, swirl=0.3),
}


@dataclass(frozen=True)
class Traits:
    """Multipliers on the shared Beyblade parameters (1.0 = unchanged), plus the pattern."""

    launch_speed: float
    steer_force: float
    damage_dealt: float
    mass: float
    damage_taken: float
    spin_decay: float
    pattern: Pattern


@dataclass(frozen=True)
class Build:
    """A 15-point stat split; 5/5/5 behaves exactly like the original Beyblade."""

    attack: int = STAT_NEUTRAL
    defense: int = STAT_NEUTRAL
    stamina: int = STAT_NEUTRAL

    def __post_init__(self) -> None:
        stats = (self.attack, self.defense, self.stamina)
        if any(type(v) is not int or not STAT_MIN <= v <= STAT_MAX for v in stats):
            raise ValueError(f"Stats must be whole numbers {STAT_MIN}-{STAT_MAX}, got {stats}")
        if sum(stats) != BUILD_POINTS:
            raise ValueError(f"Stats must total {BUILD_POINTS}, got {stats} = {sum(stats)}")

    @property
    def pattern_name(self) -> PatternName:
        if self.attack >= PATTERN_STAT:
            return "rush"
        if self.defense >= PATTERN_STAT:
            return "anchor"
        if self.stamina >= PATTERN_STAT:
            return "orbit"
        return "free"

    def traits(self) -> Traits:
        span = STAT_MAX - STAT_NEUTRAL
        atk = (self.attack - STAT_NEUTRAL) / span
        dfn = (self.defense - STAT_NEUTRAL) / span
        sta = (self.stamina - STAT_NEUTRAL) / span
        return Traits(
            launch_speed=1.0 + 0.20 * atk,
            steer_force=1.0 + 0.15 * atk,
            damage_dealt=1.0 + 0.30 * atk,
            mass=1.0 + 0.20 * dfn,
            damage_taken=1.0 - 0.25 * dfn,
            spin_decay=1.0 - 0.20 * sta,
            pattern=PATTERNS[self.pattern_name],
        )


NEUTRAL_BUILD = Build()


@dataclass(frozen=True)
class BuildPreset:
    """A ready-made Beyblade."""

    key: str
    label: str
    type_label: str
    build: Build


BUILD_PRESETS: dict[str, BuildPreset] = {
    preset.key: preset
    for preset in (
        BuildPreset("striker", "Striker", "Attack", Build(8, 4, 3)),
        BuildPreset("bastion", "Bastion", "Defense", Build(3, 8, 4)),
        BuildPreset("marathon", "Marathon", "Stamina", Build(4, 3, 8)),
        BuildPreset("vanguard", "Vanguard", "Balance", NEUTRAL_BUILD),
    )
}
