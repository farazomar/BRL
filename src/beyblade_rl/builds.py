"""Beyblade builds: ATK / DEF / STA points and the physical traits they produce."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Literal

import numpy as np

PatternName = Literal["free", "rush", "anchor", "orbit"]

STAT_MIN = 1
STAT_MAX = 9
STAT_NEUTRAL = 5
BUILD_POINTS = 15
PATTERN_STAT = 8  # Two stats this high exceed BUILD_POINTS, so a pattern is never ambiguous.


# Largest change each stat makes, reached at 1 and 9. Tuned with scripts/eval_balance.py.
ATTACK_LAUNCH_SPEED = 0.16
ATTACK_STEER_FORCE = 0.14
ATTACK_DAMAGE = 0.29
DEFENSE_MASS = 0.15
DEFENSE_DAMAGE_TAKEN = 0.47
STAMINA_SPIN_DECAY = 0.021


@dataclass(frozen=True)
class Pattern:
    """How a top moves by itself, before steering."""

    launch_angle: float  # Radians inward from the rim tangent at launch
    swirl: float = 0.0  # Sideways acceleration per unit radius at full spin
    center_pull: float = 0.0  # Extra bowl stiffness
    grip: float = 0.0  # Extra drag, so the top settles instead of swinging


PATTERNS: dict[PatternName, Pattern] = {
    "free": Pattern(launch_angle=0.25),
    "rush": Pattern(launch_angle=0.79, swirl=0.47),
    "anchor": Pattern(launch_angle=0.25, center_pull=1.05, grip=0.65),
    "orbit": Pattern(launch_angle=0.05, swirl=0.36),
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
            launch_speed=1.0 + ATTACK_LAUNCH_SPEED * atk,
            steer_force=1.0 + ATTACK_STEER_FORCE * atk,
            damage_dealt=1.0 + ATTACK_DAMAGE * atk,
            mass=1.0 + DEFENSE_MASS * dfn,
            damage_taken=1.0 - DEFENSE_DAMAGE_TAKEN * dfn,
            spin_decay=1.0 - STAMINA_SPIN_DECAY * sta,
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

ALL_BUILDS: tuple[Build, ...] = tuple(
    Build(*stats)
    for stats in product(range(STAT_MIN, STAT_MAX + 1), repeat=3)
    if sum(stats) == BUILD_POINTS
)


def random_build(rng: np.random.Generator) -> Build:
    """Draw a ready-made type half the time, otherwise any valid build."""
    if rng.random() < 0.5:
        presets = list(BUILD_PRESETS.values())
        return presets[int(rng.integers(len(presets)))].build
    return ALL_BUILDS[int(rng.integers(len(ALL_BUILDS)))]
