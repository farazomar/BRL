"""Phase 1 invariant tests for the pure-NumPy 2D Beyblade physics engine."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from beyblade_rl import (
    Beyblade,
    BeybladePhysics,
    LaunchZones,
    SimConfig,
    Stadium,
    normalize_steer,
)

_IDLE = np.array([0.0, 0.0, -1.0], dtype=np.float64)
_TRIGGER = np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _step_until_cursor_in(
    sim: BeybladePhysics,
    target_zone_0: str | None = None,
    target_zone_1: str | None = None,
    max_steps: int = 500,
):
    lz = sim.config.launch_zones
    state = sim.get_state()
    for _ in range(max_steps):
        if state.phase == 1:
            return state
        a0 = _IDLE.copy()
        a1 = _IDLE.copy()
        if target_zone_0 is not None and not state.tops[0].launched:
            if lz.classify(state.tops[0].launch_cursor) == target_zone_0:
                a0[2] = 1.0
        if target_zone_1 is not None and not state.tops[1].launched:
            if lz.classify(state.tops[1].launch_cursor) == target_zone_1:
                a1[2] = 1.0
        state, _ = sim.step(a0, a1)
    raise AssertionError("Failed to enter battle phase within max_steps")


def _launch_with_cursors(
    sim: BeybladePhysics,
    cursor_0: float,
    cursor_1: float,
    seed: int = 0,
):
    state = sim.reset(seed=seed)
    sim._launch_cursor[0] = cursor_0
    sim._launch_cursor[1] = cursor_1
    state, events = sim.step(_TRIGGER, _TRIGGER)
    assert state.phase == 1
    assert events.entered_battle
    return state


def test_physics_module_decoupled_from_ml_and_gui_libs() -> None:
    physics_path = (
        Path(__file__).resolve().parent.parent / "src" / "beyblade_rl" / "physics.py"
    )
    tree = ast.parse(physics_path.read_text(encoding="utf-8"))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported_roots.add(node.module.split(".")[0])

    forbidden = {"gymnasium", "torch", "pygame", "stable_baselines3", "pettingzoo"}
    assert imported_roots.isdisjoint(forbidden), (
        f"physics.py must not import {imported_roots & forbidden}"
    )


def test_determinism_and_fresh_array_copies() -> None:
    cfg = SimConfig(launch_zones=LaunchZones(randomize_cursor_start=True, randomize_cursor_speed=True))
    sim_a = BeybladePhysics(cfg)
    sim_b = BeybladePhysics(cfg)

    state_a = sim_a.reset(seed=12345)
    state_b = sim_b.reset(seed=12345)
    assert np.array_equal(state_a.tops[0].pos, state_b.tops[0].pos)
    assert state_a.tops[0].launch_cursor == state_b.tops[0].launch_cursor
    assert state_a.tops[0].launch_cursor_speed == state_b.tops[0].launch_cursor_speed

    # Mutating returned arrays must not corrupt internal engine state.
    saved_pos = state_a.tops[0].pos.copy()
    state_a.tops[0].pos[:] = 999.0
    state_a.tops[0].vel[:] = -999.0
    assert np.array_equal(sim_a.get_state().tops[0].pos, saved_pos)
    assert np.array_equal(sim_a.get_state().tops[0].vel, np.zeros(2))

    rng = np.random.default_rng(7)
    for _ in range(120):
        a0 = rng.uniform(-1.0, 1.0, size=3)
        a1 = rng.uniform(-1.0, 1.0, size=3)
        state_a, ev_a = sim_a.step(a0, a1)
        state_b, ev_b = sim_b.step(a0, a1)
        assert ev_a == ev_b
        assert state_a.phase == state_b.phase
        assert state_a.terminated == state_b.terminated
        assert state_a.truncated == state_b.truncated
        assert state_a.winner == state_b.winner
        for i in range(2):
            assert np.array_equal(state_a.tops[i].pos, state_b.tops[i].pos)
            assert np.array_equal(state_a.tops[i].vel, state_b.tops[i].vel)
            assert state_a.tops[i].spin == state_b.tops[i].spin


def test_launch_cursor_bounds_and_reflection() -> None:
    sim = BeybladePhysics()
    state = sim.reset(seed=0)
    assert state.tops[0].launch_cursor == pytest.approx(-1.0)
    assert state.tops[0].launch_cursor_dir == pytest.approx(1.0)

    seen_pos = False
    seen_neg_after_bounce = False
    prev_dir = state.tops[0].launch_cursor_dir
    for _ in range(sim.config.max_launch_steps - 1):
        state, _ = sim.step(_IDLE, _IDLE)
        if state.phase == 1:
            break
        c = state.tops[0].launch_cursor
        assert -1.0 <= c <= 1.0
        if c > 0.5:
            seen_pos = True
        if prev_dir > 0.0 and state.tops[0].launch_cursor_dir < 0.0:
            seen_neg_after_bounce = True
        prev_dir = state.tops[0].launch_cursor_dir

    assert seen_pos
    assert seen_neg_after_bounce


def test_green_outperforms_yellow_and_red_launches() -> None:
    cfg = SimConfig()
    sim = BeybladePhysics(cfg)

    s_green = _launch_with_cursors(sim, 0.05, 0.05, seed=1)
    s_yellow = _launch_with_cursors(sim, 0.40, 0.40, seed=1)
    s_red = _launch_with_cursors(sim, 0.85, 0.85, seed=1)

    g_speed = float(np.linalg.norm(s_green.tops[0].vel))
    y_speed = float(np.linalg.norm(s_yellow.tops[0].vel))
    r_speed = float(np.linalg.norm(s_red.tops[0].vel))

    assert s_green.tops[0].launch_zone == "green"
    assert s_yellow.tops[0].launch_zone == "yellow"
    assert s_red.tops[0].launch_zone == "red"
    assert s_green.tops[0].spin > s_yellow.tops[0].spin > s_red.tops[0].spin
    assert g_speed > y_speed > r_speed

    # Passive battle outcomes across multiple seeds: Green > Yellow and Yellow > Red.
    for match_c0, match_c1 in [(0.05, 0.40), (0.40, 0.85)]:
        for seed in range(5):
            state = _launch_with_cursors(sim, match_c0, match_c1, seed=seed)
            while not state.done:
                state, _ = sim.step(_IDLE, _IDLE)
            assert state.terminated
            assert state.winner == 0


def test_launch_timeout_forces_weak_red_launch() -> None:
    cfg = SimConfig()
    sim = BeybladePhysics(cfg)
    state = sim.reset(seed=0)
    lz = cfg.launch_zones

    for _ in range(cfg.max_launch_steps):
        state, _ = sim.step(_IDLE, _IDLE)
        if state.phase == 1:
            break

    assert state.phase == 1
    for i in range(2):
        assert state.tops[i].launched
        assert state.tops[i].launch_timed_out
        assert state.tops[i].launch_zone == "red"
        assert state.tops[i].spin == pytest.approx(
            cfg.beyblade.max_spin * lz.timeout_spin_ratio
        )
        assert np.linalg.norm(state.tops[i].vel) == pytest.approx(
            cfg.beyblade.max_launch_speed * lz.timeout_speed_ratio
        )


def test_randomized_cursor_start_and_speed_honor_bounds() -> None:
    lz = LaunchZones(
        randomize_cursor_start=True,
        randomize_cursor_speed=True,
        cursor_speed_range=(1.1, 2.4),
    )
    sim = BeybladePhysics(SimConfig(launch_zones=lz))

    cursors = set()
    speeds = set()
    for seed in range(20):
        state = sim.reset(seed=seed)
        for i in range(2):
            c = state.tops[i].launch_cursor
            d = state.tops[i].launch_cursor_dir
            spd = state.tops[i].launch_cursor_speed
            assert -1.0 <= c <= 1.0
            assert d in (-1.0, 1.0)
            assert 1.1 <= spd <= 2.4
            cursors.add(round(c, 6))
            speeds.add(round(spd, 6))

    assert len(cursors) > 10
    assert len(speeds) > 10


def test_spin_never_increases_after_launch_and_events_match() -> None:
    sim = BeybladePhysics()
    rng = np.random.default_rng(99)

    for seed in range(10):
        state = sim.reset(seed=seed)
        state = _step_until_cursor_in(sim, "green", "yellow")
        prev_spins = [state.tops[0].spin, state.tops[1].spin]

        while not state.done:
            # Vary action[2] wildly in battle to prove spin is read-only.
            a0 = rng.uniform(-1.0, 1.0, size=3)
            a1 = rng.uniform(-1.0, 1.0, size=3)
            state, events = sim.step(a0, a1)
            for i in range(2):
                cur_spin = state.tops[i].spin
                assert 0.0 <= cur_spin <= prev_spins[i] + 1e-12
                assert events.spin_loss[i] == pytest.approx(
                    prev_spins[i] - cur_spin, abs=1e-9
                )
                prev_spins[i] = cur_spin


def test_normalize_steer_prevents_diagonal_boost() -> None:
    diag = normalize_steer(np.array([1.0, 1.0]))
    card = normalize_steer(np.array([1.0, 0.0]))
    sub = normalize_steer(np.array([0.3, -0.4]))

    assert np.linalg.norm(diag) == pytest.approx(1.0)
    assert np.linalg.norm(card) == pytest.approx(1.0)
    assert np.allclose(sub, [0.3, -0.4])

    with pytest.raises(ValueError):
        normalize_steer(np.array([1.0, 0.0, 0.0]))
    with pytest.raises(ValueError):
        normalize_steer(np.array([float("nan"), 0.0]))


def test_steering_accelerates_curves_and_bowl_restores_to_center() -> None:
    # Isolate single-top kinematics by placing top 1 far from top 0 with zero launch speed.
    cfg = SimConfig(
        stadium=Stadium(radius=2.0, bowl_stiffness=4.0, spawn_radius=0.5, knockout_pocket_angles=()),
        beyblade=Beyblade(
            radius=0.05,
            linear_drag=0.0,
            max_steer_force=2.5,
            base_spin_decay=0.1,
            max_speed=5.0,
        ),
    )

    def make_battle(pos0: tuple[float, float], vel0: tuple[float, float]) -> BeybladePhysics:
        sim = BeybladePhysics(cfg)
        sim.reset(seed=0)
        sim._phase = 1
        sim._spin[:] = 100.0
        sim._pos[0] = np.array(pos0, dtype=np.float64)
        sim._vel[0] = np.array(vel0, dtype=np.float64)
        sim._pos[1] = np.array([0.0, -1.2], dtype=np.float64)
        sim._vel[1] = np.array([0.0, 0.0], dtype=np.float64)
        return sim

    # Bowl restores off-center stationary top toward (0, 0).
    sim_bowl = make_battle((0.8, 0.0), (0.0, 0.0))
    s_bowl, _ = sim_bowl.step(_IDLE, _IDLE)
    assert s_bowl.tops[0].bowl_force[0] < 0.0
    assert s_bowl.tops[0].vel[0] < 0.0
    assert s_bowl.tops[0].pos[0] < 0.8

    # Aligned vs neutral vs opposing steering.
    sim_aligned = make_battle((0.0, 0.0), (1.0, 0.0))
    sim_neutral = make_battle((0.0, 0.0), (1.0, 0.0))
    sim_oppose = make_battle((0.0, 0.0), (1.0, 0.0))
    sim_perp = make_battle((0.0, 0.0), (1.0, 0.0))

    s_al, _ = sim_aligned.step([1.0, 0.0, 0.0], _IDLE)
    s_ne, _ = sim_neutral.step([0.0, 0.0, 0.0], _IDLE)
    s_op, _ = sim_oppose.step([-1.0, 0.0, 0.0], _IDLE)
    s_pe, _ = sim_perp.step([0.0, 1.0, 0.0], _IDLE)

    assert np.linalg.norm(s_al.tops[0].vel) > np.linalg.norm(s_ne.tops[0].vel)
    assert np.linalg.norm(s_op.tops[0].vel) < np.linalg.norm(s_ne.tops[0].vel)
    assert s_pe.tops[0].vel[1] > 0.0

    # Diagonal steer must yield identical thrust magnitude to cardinal steer.
    sim_diag = make_battle((0.0, 0.0), (0.0, 0.0))
    sim_card = make_battle((0.0, 0.0), (0.0, 0.0))
    s_diag, _ = sim_diag.step([1.0, 1.0, 0.0], _IDLE)
    s_card, _ = sim_card.step([1.0, 0.0, 0.0], _IDLE)
    assert np.linalg.norm(s_diag.tops[0].steer_force) == pytest.approx(
        np.linalg.norm(s_card.tops[0].steer_force)
    )
    assert np.linalg.norm(s_diag.tops[0].vel) == pytest.approx(
        np.linalg.norm(s_card.tops[0].vel)
    )


def test_collision_attacker_advantage_and_no_overlap() -> None:
    cfg = SimConfig(
        stadium=Stadium(radius=2.0, bowl_stiffness=0.001, knockout_pocket_angles=()),
        beyblade=Beyblade(
            radius=0.1,
            linear_drag=0.0,
            base_spin_decay=0.01,
            linear_spin_decay=0.0,
            collision_spin_loss_base=4.0,
            collision_spin_loss_speed_coeff=6.0,
            attacker_advantage=0.35,
            max_speed=5.0,
        ),
        substeps_per_step=1,
    )
    sim = BeybladePhysics(cfg)
    sim.reset(seed=0)
    sim._phase = 1
    sim._spin[:] = 100.0
    sim._pos[0] = np.array([-0.09, 0.0], dtype=np.float64)
    sim._pos[1] = np.array([0.09, 0.0], dtype=np.float64)
    sim._vel[0] = np.array([2.0, 0.0], dtype=np.float64)  # faster attacker
    sim._vel[1] = np.array([0.0, 0.0], dtype=np.float64)  # stationary defender

    state, events = sim.step(_IDLE, _IDLE)
    assert events.beyblade_collisions == 1
    assert events.spin_loss[0] > 0.0
    assert events.spin_loss[1] > 0.0
    assert events.spin_loss[0] < events.spin_loss[1]
    assert np.linalg.norm(state.tops[1].pos - state.tops[0].pos) >= 2.0 * cfg.beyblade.radius - 1e-9
    # Momentum transfer: attacker slows, defender moves right.
    assert state.tops[1].vel[0] > 0.0


def test_wall_bounce_reflects_and_drains_spin() -> None:
    cfg = SimConfig(
        stadium=Stadium(
            radius=1.0,
            bowl_stiffness=0.001,
            wall_restitution=0.7,
            rim_over_speed=5.0,
            knockout_pocket_angles=(),
        ),
        beyblade=Beyblade(
            radius=0.08,
            linear_drag=0.0,
            base_spin_decay=0.01,
            linear_spin_decay=0.0,
            wall_spin_loss_base=2.0,
            wall_spin_loss_speed_coeff=3.0,
            max_speed=5.0,
        ),
        substeps_per_step=1,
    )
    sim = BeybladePhysics(cfg)
    sim.reset(seed=0)
    sim._phase = 1
    sim._spin[:] = 100.0
    sim._pos[0] = np.array([0.915, 0.0], dtype=np.float64)
    sim._vel[0] = np.array([1.5, 0.0], dtype=np.float64)
    sim._pos[1] = np.array([0.0, 0.0], dtype=np.float64)
    sim._vel[1] = np.array([0.0, 0.0], dtype=np.float64)

    state, events = sim.step(_IDLE, _IDLE)
    assert events.wall_collisions[0] == 1
    assert not state.tops[0].ring_out
    assert state.tops[0].pos[0] <= cfg.stadium.radius - cfg.beyblade.radius + 1e-9
    assert state.tops[0].vel[0] < 0.0
    assert events.spin_loss[0] > events.spin_loss[1]


def test_win_conditions_spin_out_ring_out_and_time_limit() -> None:
    # 1. Spin-Out
    sim = BeybladePhysics()
    sim.reset(seed=0)
    sim._phase = 1
    sim._spin[:] = np.array([0.01, 50.0])
    state, _ = sim.step(_IDLE, _IDLE)
    assert state.terminated
    assert not state.truncated
    assert state.winner == 1
    assert state.termination_reason == "spin_out"

    # 2. Knockout-pocket Ring-Out (pocket at angle 0.0)
    sim = BeybladePhysics()
    sim.reset(seed=0)
    sim._phase = 1
    sim._spin[:] = 100.0
    sim._pos[0] = np.array([0.995, 0.0], dtype=np.float64)
    sim._vel[0] = np.array([1.0, 0.0], dtype=np.float64)
    sim._pos[1] = np.array([0.0, 0.0], dtype=np.float64)
    sim._vel[1] = np.array([0.0, 0.0], dtype=np.float64)
    state, _ = sim.step(_IDLE, _IDLE)
    assert state.terminated
    assert state.tops[0].ring_out
    assert state.winner == 1
    assert state.termination_reason == "ring_out"

    # 3. High-speed rim-over Ring-Out (no pockets)
    cfg_rim = SimConfig(
        stadium=Stadium(radius=1.0, rim_over_speed=2.0, knockout_pocket_angles=()),
        beyblade=Beyblade(max_speed=4.0),
        substeps_per_step=1,
    )
    sim_rim = BeybladePhysics(cfg_rim)
    sim_rim.reset(seed=0)
    sim_rim._phase = 1
    sim_rim._spin[:] = 100.0
    sim_rim._pos[0] = np.array([0.0, 0.91], dtype=np.float64)
    sim_rim._vel[0] = np.array([0.0, 3.0], dtype=np.float64)
    sim_rim._pos[1] = np.array([0.0, 0.0], dtype=np.float64)
    sim_rim._vel[1] = np.array([0.0, 0.0], dtype=np.float64)
    state, _ = sim_rim.step(_IDLE, _IDLE)
    assert state.terminated
    assert state.tops[0].ring_out
    assert state.winner == 1
    assert state.termination_reason == "ring_out"

    # 4. Time limit truncation
    cfg_short = SimConfig(
        beyblade=Beyblade(base_spin_decay=0.01, linear_spin_decay=0.0),
        max_battle_seconds=0.1,
    )
    sim_short = BeybladePhysics(cfg_short)
    sim_short.reset(seed=0)
    state = _launch_with_cursors(sim_short, 0.0, 0.0, seed=0)
    while not state.done:
        state, _ = sim_short.step(_IDLE, _IDLE)
    assert state.truncated
    assert not state.terminated
    assert state.winner is None
    assert state.termination_reason == "time_limit"


def test_numerical_stability_fuzz_and_exact_overlap_and_bad_actions() -> None:
    cfg = SimConfig(launch_zones=LaunchZones(randomize_cursor_start=True, randomize_cursor_speed=True))
    sim = BeybladePhysics(cfg)
    rng = np.random.default_rng(2026)

    for seed in range(60):
        state = sim.reset(seed=seed)
        while not state.done:
            a0 = rng.uniform(-1.0, 1.0, size=3)
            a1 = rng.uniform(-1.0, 1.0, size=3)
            state, _ = sim.step(a0, a1)
            for i in range(2):
                top = state.tops[i]
                assert np.all(np.isfinite(top.pos))
                assert np.all(np.isfinite(top.vel))
                assert np.all(np.isfinite(top.steer_force))
                assert np.all(np.isfinite(top.bowl_force))
                assert math.isfinite(top.spin)
                assert top.spin >= 0.0
                assert float(np.linalg.norm(top.vel)) <= cfg.beyblade.max_speed + 1e-9

    # Exact-overlap collision (dist == 0) must not divide by zero or produce NaNs.
    sim.reset(seed=0)
    sim._phase = 1
    sim._spin[:] = 100.0
    sim._pos[0] = np.array([0.0, 0.0], dtype=np.float64)
    sim._pos[1] = np.array([0.0, 0.0], dtype=np.float64)
    sim._vel[0] = np.array([0.0, 0.0], dtype=np.float64)
    sim._vel[1] = np.array([0.0, 0.0], dtype=np.float64)
    state, events = sim.step(_IDLE, _IDLE)
    assert np.linalg.norm(state.tops[1].pos - state.tops[0].pos) >= (
        2.0 * cfg.beyblade.radius - 1e-9
    )
    for i in range(2):
        assert np.all(np.isfinite(state.tops[i].pos))
        assert np.all(np.isfinite(state.tops[i].vel))
        assert math.isfinite(state.tops[i].spin)

    # Approaching exact-overlap (same pos, tiny offset smaller than 1 step) resolves cleanly.
    sim.reset(seed=0)
    sim._phase = 1
    sim._spin[:] = 100.0
    sim._pos[0] = np.array([-0.02, 0.0], dtype=np.float64)
    sim._pos[1] = np.array([0.02, 0.0], dtype=np.float64)
    sim._vel[0] = np.array([1.0, 0.0], dtype=np.float64)
    sim._vel[1] = np.array([-1.0, 0.0], dtype=np.float64)
    state, events = sim.step(_IDLE, _IDLE)
    assert events.beyblade_collisions >= 1
    for i in range(2):
        assert np.all(np.isfinite(state.tops[i].pos))
        assert np.all(np.isfinite(state.tops[i].vel))
        assert math.isfinite(state.tops[i].spin)

    # Calling step after done returns unchanged state without error.
    sim._terminated = True
    done_state, done_events = sim.step(_IDLE, _IDLE)
    assert done_state.done
    assert done_events.spin_loss == (0.0, 0.0)
    assert done_events.beyblade_collisions == 0

    # Invalid action validation.
    with pytest.raises(ValueError):
        sim.step(np.array([float("nan"), 0.0, 0.0]), _IDLE)
    with pytest.raises(ValueError):
        sim.step(np.array([0.0, 0.0]), _IDLE)
