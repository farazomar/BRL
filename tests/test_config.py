"""Phase 0 tests for package layout and immutable configuration dataclasses."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

import beyblade_rl
from beyblade_rl import Beyblade, LaunchResult, LaunchZones, Rewards, SimConfig, Stadium
from beyblade_rl import config as config_module


def test_package_exports() -> None:
    assert beyblade_rl.__version__ == "0.1.0"
    assert Beyblade is config_module.Beyblade
    assert LaunchResult is config_module.LaunchResult
    assert LaunchZones is config_module.LaunchZones
    assert Rewards is config_module.Rewards
    assert SimConfig is config_module.SimConfig
    assert Stadium is config_module.Stadium


def test_defaults_match_project_plan() -> None:
    cfg = SimConfig()
    assert cfg.dt == pytest.approx(1.0 / 120.0)
    assert cfg.step_dt == pytest.approx(cfg.dt * cfg.substeps_per_step)
    assert cfg.max_launch_steps == math.ceil(
        cfg.launch_zones.timeout_seconds / cfg.step_dt
    )
    assert cfg.max_battle_steps == math.ceil(cfg.max_battle_seconds / cfg.step_dt)

    lz = cfg.launch_zones
    assert lz.green_max == pytest.approx(0.22)
    assert lz.yellow_max == pytest.approx(0.58)
    assert lz.green_spin_range == (0.90, 1.00)
    assert lz.yellow_spin_range == (0.65, 0.89)
    assert lz.red_spin_range == (0.35, 0.64)
    assert lz.green_speed_range == (1.00, 1.00)
    assert lz.yellow_speed_range == (0.75, 0.85)
    assert lz.red_speed_range == (0.50, 0.65)

    r = cfg.rewards
    assert r.win == pytest.approx(10.0)
    assert r.loss == pytest.approx(-10.0)
    assert r.draw == pytest.approx(-2.0)


def test_dataclasses_are_frozen() -> None:
    cfg = SimConfig()
    result = cfg.launch_zones.evaluate(0.0)

    with pytest.raises(FrozenInstanceError):
        cfg.dt = 1.0 / 60.0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        cfg.stadium.radius = 2.0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        cfg.beyblade.max_spin = 200.0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        cfg.launch_zones.green_max = 0.3  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        cfg.rewards.win = 100.0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        result.spin_ratio = 0.5  # type: ignore[misc]


def test_launch_zone_classification_and_boundaries() -> None:
    lz = LaunchZones()
    assert lz.classify(0.0) == "green"
    assert lz.classify(0.22) == "green"
    assert lz.classify(-0.22) == "green"
    assert lz.classify(0.221) == "yellow"
    assert lz.classify(0.58) == "yellow"
    assert lz.classify(-0.58) == "yellow"
    assert lz.classify(0.581) == "red"
    assert lz.classify(1.0) == "red"
    assert lz.classify(-1.0) == "red"

    center = lz.evaluate(0.0)
    assert center.zone == "green"
    assert center.spin_ratio == pytest.approx(1.00)
    assert center.speed_ratio == pytest.approx(1.00)
    assert center.angle_jitter == pytest.approx(lz.green_angle_jitter)

    green_edge = lz.evaluate(0.22)
    assert green_edge.zone == "green"
    assert green_edge.spin_ratio == pytest.approx(0.90)
    assert green_edge.speed_ratio == pytest.approx(1.00)

    yellow_edge = lz.evaluate(0.58)
    assert yellow_edge.zone == "yellow"
    assert yellow_edge.spin_ratio == pytest.approx(0.65)
    assert yellow_edge.speed_ratio == pytest.approx(0.75)

    red_edge = lz.evaluate(1.0)
    assert red_edge.zone == "red"
    assert red_edge.spin_ratio == pytest.approx(0.35)
    assert red_edge.speed_ratio == pytest.approx(0.50)

    timeout = lz.timeout_result()
    assert timeout.zone == "red"
    assert timeout.spin_ratio == pytest.approx(lz.timeout_spin_ratio)
    assert timeout.speed_ratio == pytest.approx(lz.timeout_speed_ratio)
    assert timeout.angle_jitter == pytest.approx(lz.timeout_angle_jitter)


def test_launch_zone_symmetry_and_monotonicity() -> None:
    lz = LaunchZones()
    samples = np.linspace(0.0, 1.0, 101)
    results = [lz.evaluate(float(c)) for c in samples]

    for c, pos_res in zip(samples, results):
        neg_res = lz.evaluate(float(-c))
        assert neg_res == pos_res

    spin_ratios = [r.spin_ratio for r in results]
    speed_ratios = [r.speed_ratio for r in results]
    jitters = [r.angle_jitter for r in results]

    assert all(a > b for a, b in zip(spin_ratios, spin_ratios[1:]))
    assert all(a >= b for a, b in zip(speed_ratios, speed_ratios[1:]))
    assert all(a <= b for a, b in zip(jitters, jitters[1:]))


def test_invalid_configs_raise_value_error() -> None:
    with pytest.raises(ValueError):
        Stadium(radius=0.0)
    with pytest.raises(ValueError):
        Stadium(bowl_stiffness=-1.0)
    with pytest.raises(ValueError):
        Stadium(wall_restitution=1.1)
    with pytest.raises(ValueError):
        Stadium(spawn_radius=1.0)
    with pytest.raises(ValueError):
        Stadium(spawn_angles=(0.0,))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Stadium(pocket_half_angle=math.pi / 2.0)
    with pytest.raises(ValueError):
        Stadium(knockout_pocket_angles=(0.0, 0.1), pocket_half_angle=0.2)

    with pytest.raises(ValueError):
        Beyblade(mass=0.0)
    with pytest.raises(ValueError):
        Beyblade(restitution=-0.1)
    with pytest.raises(ValueError):
        Beyblade(attacker_advantage=1.0)
    with pytest.raises(ValueError):
        Beyblade(base_spin_decay=0.0)

    with pytest.raises(ValueError):
        LaunchZones(green_max=0.6, yellow_max=0.58)
    with pytest.raises(ValueError):
        LaunchZones(green_spin_range=(0.85, 1.00))
    with pytest.raises(ValueError):
        LaunchZones(yellow_speed_range=(0.50, 0.60))
    with pytest.raises(ValueError):
        LaunchZones(timeout_seconds=0.0)
    with pytest.raises(ValueError):
        LaunchZones(cursor_speed_range=(2.0, 1.0))
    with pytest.raises(ValueError):
        LaunchZones(trigger_threshold=1.5)
    with pytest.raises(ValueError):
        LaunchZones().classify(float("nan"))
    with pytest.raises(ValueError):
        LaunchZones().evaluate(float("inf"))

    with pytest.raises(ValueError):
        Rewards(win=0.0)
    with pytest.raises(ValueError):
        Rewards(loss=0.0)
    with pytest.raises(ValueError):
        Rewards(draw=1.0)
    with pytest.raises(ValueError):
        Rewards(spin_drain_scale=-0.01)

    with pytest.raises(ValueError):
        SimConfig(dt=0.0)
    with pytest.raises(ValueError):
        SimConfig(substeps_per_step=0)
    with pytest.raises(ValueError):
        SimConfig(stadium=Stadium(radius=0.5, spawn_radius=0.45), beyblade=Beyblade(radius=0.08))
    with pytest.raises(ValueError):
        SimConfig(beyblade=Beyblade(radius=1.0))
