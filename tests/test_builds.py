"""Phase 6 tests for Beyblade builds and per-player physics."""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest

import beyblade_rl.builds as builds_module
from beyblade_rl import BeybladePhysics, SimConfig
from beyblade_rl.builds import BUILD_PRESETS, NEUTRAL_BUILD, Build
from beyblade_rl.opponents import ChaserBot, RimAvoiderBot
from beyblade_rl.stadiums import STADIUM_PRESETS

ALL_BUILDS = [Build(*s) for s in product(range(1, 10), repeat=3) if sum(s) == 15]
# Recorded from the engine before builds existed:
# (seed, winner, steps, P1 spin, P2 spin, P1 x), ChaserBot vs RimAvoiderBot.
GOLDEN = [
    (0, 0, 273, 19.90048593428874, 0.0, -0.06875723762366102),
    (1, 0, 266, 18.49743860949496, 0.0, -0.08687567693338244),
    (2, 0, 250, 8.018970006472479, 0.0, -0.10718284143432844),
    (3, 0, 259, 22.54824511372008, 0.0, -0.09077966248795681),
]


def _ratio(constant: str) -> float:
    """Expected effect of a stat at 7 (half its largest change) relative to one at 3."""
    half = getattr(builds_module, constant) / 2
    assert half > 0
    return (1 + half) / (1 - half)


def _battle(builds, pos=None, vel=None, spin=80.0, config=None) -> BeybladePhysics:
    sim = BeybladePhysics(config or SimConfig(), builds)
    sim.reset(seed=0)
    sim._launch_cursor[:] = 0.0
    sim.step([0, 0, 1], [0, 0, 1])
    sim._spin[:] = spin
    if pos is not None:
        sim._pos[:] = pos
    if vel is not None:
        sim._vel[:] = vel
    return sim


def test_build_rules_and_presets() -> None:
    assert len(ALL_BUILDS) == 61
    for bad in ((5, 5, 6), (0, 6, 9), (10, 4, 1), (5.0, 5, 5), (True, 5, 9)):
        with pytest.raises(ValueError):
            Build(*bad)
    patterns = {key: preset.build.pattern_name for key, preset in BUILD_PRESETS.items()}
    assert patterns == {
        "striker": "rush", "bastion": "anchor", "marathon": "orbit", "vanguard": "free"
    }
    for b in ALL_BUILDS:
        assert sum(v >= 8 for v in (b.attack, b.defense, b.stamina)) <= 1
        assert (b.pattern_name == "free") == (max(b.attack, b.defense, b.stamina) < 8)


def test_neutral_build_reproduces_original_engine() -> None:
    cfg = SimConfig()
    sim = BeybladePhysics(cfg)
    for seed, winner, steps, spin_0, spin_1, x_0 in GOLDEN:
        state = sim.reset(seed)
        p1, p2 = ChaserBot(), RimAvoiderBot()
        while not state.done:
            state, _ = sim.step(p1.act(state, 0, cfg), p2.act(state, 1, cfg))
        assert (state.winner, state.step_count) == (winner, steps)
        actual = (state.tops[0].spin, state.tops[1].spin, state.tops[0].pos[0])
        assert actual == pytest.approx((spin_0, spin_1, x_0), abs=1e-6)


def test_attack_raises_launch_speed_steering_and_damage() -> None:
    strong, weak = Build(7, 4, 4), Build(3, 6, 6)  # both "free", so only stats differ
    sim = _battle((strong, weak))
    speed = np.linalg.norm(sim._vel, axis=1)
    assert speed[0] / speed[1] == pytest.approx(_ratio("ATTACK_LAUNCH_SPEED"))

    pushes = []
    for build in (Build(7, 5, 3), Build(3, 5, 7)):  # equal DEF, so equal mass
        sim = _battle((build, NEUTRAL_BUILD), pos=[[0, 0], [0.5, 0]], vel=np.zeros((2, 2)))
        sim.step([0, 1, 0], [0, 0, 0])
        pushes.append(sim._vel[0, 1])
    assert pushes[0] / pushes[1] == pytest.approx(_ratio("ATTACK_STEER_FORCE"), rel=1e-3)

    # A symmetric head-on hit: the stronger attacker's opponent loses more spin.
    a, b = Build(7, 5, 3), Build(3, 5, 7)
    sim = _battle((a, b), pos=[[-0.08, 0], [0.08, 0]], vel=[[1, 0], [-1, 0]])
    sim._traits = tuple(t.__class__(**{**t.__dict__, "spin_decay": 0.0}) for t in sim._traits)
    _, events = sim.step([0, 0, 0], [0, 0, 0])
    assert events.beyblade_collisions == 1
    ratio = events.spin_loss[1] / events.spin_loss[0]
    assert ratio == pytest.approx(_ratio("ATTACK_DAMAGE"), rel=1e-6)


def test_defense_adds_weight_and_reduces_damage() -> None:
    heavy, light = Build(4, 7, 4), Build(6, 3, 6)
    cfg = SimConfig()
    # Equal head-on speeds: the heavy top is pushed back less, and momentum is conserved.
    sim = _battle((heavy, light), pos=[[-0.079, 0], [0.079, 0]], vel=[[1, 0], [-1, 0]])
    masses = np.array([t.mass for t in sim._traits]) * cfg.beyblade.mass
    before = float(masses @ sim._vel[:, 0])
    sim.step([0, 0, 0], [0, 0, 0])
    assert abs(sim._vel[0, 0]) < abs(sim._vel[1, 0])
    # Bowl and drag act briefly within the step, so allow a small drift.
    assert float(masses @ sim._vel[:, 0]) == pytest.approx(before, abs=0.02)

    # The bowl accelerates every weight equally.
    still = _battle((heavy, light), pos=[[0, 0.5], [0, -0.5]], vel=np.zeros((2, 2)))
    still.step([0, 0, 0], [0, 0, 0])
    assert still._vel[0, 1] == pytest.approx(-still._vel[1, 1], rel=1e-3)

    losses = []
    for build in (Build(4, 7, 4), Build(6, 5, 4), Build(7, 4, 4)):
        wall = _battle((build, NEUTRAL_BUILD), pos=[[0, 0.915], [0, 0]], vel=[[0, 2], [0, 0]])
        wall._traits = (
            wall._traits[0].__class__(**{**wall._traits[0].__dict__, "spin_decay": 0.0}),
            wall._traits[1],
        )
        _, events = wall.step([0, 0, 0], [0, 0, 0])
        assert events.wall_collisions[0] == 1
        losses.append(events.spin_loss[0])
    assert losses[0] < losses[1] < losses[2]


def test_stamina_slows_spin_decay() -> None:
    sim = _battle(
        (Build(4, 4, 7), Build(6, 6, 3)), pos=[[-0.3, 0], [0.3, 0]], vel=np.zeros((2, 2))
    )
    _, events = sim.step([0, 0, 0], [0, 0, 0])
    ratio = events.spin_loss[1] / events.spin_loss[0]
    assert ratio == pytest.approx(_ratio("STAMINA_SPIN_DECAY"), rel=1e-3)


@pytest.mark.parametrize("stadium", STADIUM_PRESETS)
def test_patterns_move_differently_without_knocking_themselves_out(stadium: str) -> None:
    config = SimConfig(stadium=STADIUM_PRESETS[stadium].stadium)
    radius = {}
    for key, preset in BUILD_PRESETS.items():
        sim = _battle((preset.build, preset.build), config=config)
        distances = []
        state = sim.get_state()
        while not state.done:
            state, _ = sim.step([0, 0, 0], [0, 0, 0])
            distances.append(float(np.hypot(*state.tops[0].pos)))
        assert "ring_out" not in (state.termination_reason or "")
        # Same five seconds for all: longer matches would include more low-spin drift.
        radius[key] = np.mean(distances[:300])
    assert radius["bastion"] < 0.9 * radius["vanguard"]
    assert radius["vanguard"] < radius["marathon"] < radius["striker"]


def test_every_build_is_stable_and_spin_never_rises() -> None:
    rng = np.random.default_rng(0)
    sim = BeybladePhysics()
    for k, build in enumerate(ALL_BUILDS):
        state = sim.reset(seed=k, builds=(build, ALL_BUILDS[-1 - k]))
        assert sim.builds[0] == build
        previous = None
        for _ in range(400):
            state, _ = sim.step(rng.uniform(-1, 1, 3), rng.uniform(-1, 1, 3))
            assert all(np.all(np.isfinite([*t.pos, *t.vel, t.spin])) for t in state.tops)
            if state.phase == 1:
                spins = [t.spin for t in state.tops]
                if previous is not None:
                    assert spins[0] <= previous[0] and spins[1] <= previous[1]
                previous = spins
            if state.done:
                break


def test_builds_persist_until_changed_and_need_two() -> None:
    pair = (Build(8, 4, 3), Build(3, 8, 4))
    sim = BeybladePhysics(builds=pair)
    sim.reset(seed=1)
    assert sim.builds == pair
    sim.reset(seed=1, builds=(NEUTRAL_BUILD, NEUTRAL_BUILD))
    assert sim.builds == (NEUTRAL_BUILD, NEUTRAL_BUILD)
    with pytest.raises(ValueError):
        sim.reset(seed=1, builds=(NEUTRAL_BUILD,))  # type: ignore[arg-type]
