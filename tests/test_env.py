"""Phase 3 tests for scripted opponents and the Gymnasium BeybladeEnv wrapper."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from beyblade_rl import Beyblade, BeybladePhysics, LaunchZones, SimConfig, Stadium
from beyblade_rl.env import OBS_DIM, BeybladeEnv, EnvFactory, build_observation, compute_reward
from beyblade_rl.opponents import (
    GREEN_OPPONENTS,
    ChaserBot,
    MixedBot,
    RimAvoiderBot,
    StationaryBot,
    make_opponent,
)
from beyblade_rl.self_play import play_matchup
from beyblade_rl.physics import StepEvents


@pytest.mark.parametrize("opponent_name", ["stationary", "chaser", "rim_avoider"])
def test_gymnasium_check_env_zero_warnings(opponent_name: str) -> None:
    env = BeybladeEnv(opponent=opponent_name)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            check_env(env, skip_render_check=True)
        assert not caught, f"check_env emitted warnings: {[str(w.message) for w in caught]}"
    finally:
        env.close()


def test_gymnasium_check_env_randomized_and_render() -> None:
    rand_cfg = SimConfig(
        launch_zones=LaunchZones(randomize_cursor_start=True, randomize_cursor_speed=True)
    )
    env_rand = BeybladeEnv(config=rand_cfg, opponent="rim_avoider")
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            check_env(env_rand, skip_render_check=True)
        assert not caught, f"check_env emitted warnings: {[str(w.message) for w in caught]}"
    finally:
        env_rand.close()

    env_render = BeybladeEnv(opponent="chaser", render_mode="rgb_array")
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            check_env(env_render, skip_render_check=False)
        unexpected = [
            str(w.message)
            for w in caught
            if "Not able to test alternative render modes" not in str(w.message)
        ]
        assert not unexpected, f"check_env emitted warnings: {unexpected}"
        frame = env_render.render()
        assert frame is not None and frame.shape == (720, 960, 3) and frame.dtype == np.uint8
    finally:
        env_render.close()


def test_env_determinism_and_fresh_obs_copies() -> None:
    env_a = BeybladeEnv(opponent="chaser")
    env_b = BeybladeEnv(opponent="chaser")
    try:
        obs_a, info_a = env_a.reset(seed=42)
        obs_b, info_b = env_b.reset(seed=42)
        assert obs_a.shape == (OBS_DIM,)
        assert obs_a.dtype == np.float32
        assert np.array_equal(obs_a, obs_b)
        assert info_a == info_b

        saved = obs_a.copy()
        obs_a[:] = 999.0
        obs_a2, _ = env_a.reset(seed=42)
        assert np.array_equal(obs_a2, saved)

        rng = np.random.default_rng(123)
        for _ in range(100):
            act = rng.uniform(-1.0, 1.0, size=3).astype(np.float32)
            oa, ra, ta, tra, _ = env_a.step(act)
            ob, rb, tb, trb, _ = env_b.step(act)
            assert np.array_equal(oa, ob)
            assert ra == rb
            assert ta == tb
            assert tra == trb
            if ta or tra:
                break
    finally:
        env_a.close()
        env_b.close()


def test_ego_centric_observation_symmetry() -> None:
    cfg = SimConfig()
    sim = BeybladePhysics(cfg)
    sim.reset(seed=0)
    sim._phase = 1
    sim._launched = [True, True]
    sim._spin[:] = [80.0, 80.0]
    sim._pos[0] = np.array([-0.5, 0.2], dtype=np.float64)
    sim._pos[1] = np.array([0.5, -0.2], dtype=np.float64)
    sim._vel[0] = np.array([0.4, -0.3], dtype=np.float64)
    sim._vel[1] = np.array([-0.4, 0.3], dtype=np.float64)
    state = sim.get_state()

    obs0 = build_observation(state, 0, cfg)
    obs1 = build_observation(state, 1, cfg)

    assert obs0.shape == (OBS_DIM,)
    # Equal spins/distances -> matching magnitudes, negated x/y positions and velocities.
    assert np.allclose(obs0[6:8], -obs1[6:8])
    assert np.allclose(obs0[8:10], -obs1[8:10])
    assert obs0[10] == pytest.approx(obs1[10])
    assert obs0[11] == pytest.approx(obs1[11])
    assert np.allclose(obs0[19:21], -obs1[19:21])
    assert np.allclose(obs0[21:23], -obs1[21:23])
    assert obs0[23] == pytest.approx(obs1[23])


def test_anti_exploit_rewards() -> None:
    cfg = SimConfig()
    sim = BeybladePhysics(cfg)
    s0 = sim.reset(seed=0)
    zero_ev = StepEvents(
        spin_loss=(0.0, 0.0),
        beyblade_collisions=0,
        wall_collisions=(0, 0),
        launched_this_step=(False, False),
        entered_battle=False,
    )
    assert compute_reward(s0, zero_ev, 0, cfg) == pytest.approx(0.0)

    # Equal spin loss -> zero shaping reward (no survival bonus).
    eq_ev = StepEvents(
        spin_loss=(1.2, 1.2),
        beyblade_collisions=0,
        wall_collisions=(0, 0),
        launched_this_step=(False, False),
        entered_battle=False,
    )
    sim._phase = 1
    assert compute_reward(sim.get_state(), eq_ev, 0, cfg) == pytest.approx(0.0)

    # Opponent loses more spin -> positive delta reward.
    adv_ev = StepEvents(
        spin_loss=(1.0, 3.0),
        beyblade_collisions=1,
        wall_collisions=(0, 0),
        launched_this_step=(False, False),
        entered_battle=False,
    )
    assert compute_reward(sim.get_state(), adv_ev, 0, cfg) == pytest.approx(
        cfg.rewards.spin_drain_scale * 2.0
    )
    assert compute_reward(sim.get_state(), adv_ev, 1, cfg) == pytest.approx(
        -cfg.rewards.spin_drain_scale * 2.0
    )

    # Terminal rewards (+10 win, -10 loss, -2 draw/timeout).
    sim._terminated = True
    sim._winner = 0
    assert compute_reward(sim.get_state(), zero_ev, 0, cfg) == pytest.approx(10.0)
    assert compute_reward(sim.get_state(), zero_ev, 1, cfg) == pytest.approx(-10.0)

    sim._winner = None
    assert compute_reward(sim.get_state(), zero_ev, 0, cfg) == pytest.approx(-2.0)

    sim._terminated = False
    sim._truncated = True
    assert compute_reward(sim.get_state(), zero_ev, 0, cfg) == pytest.approx(-2.0)


def test_scripted_opponents_and_factory() -> None:
    assert isinstance(make_opponent("stationary"), StationaryBot)
    assert isinstance(make_opponent("chaser"), ChaserBot)
    assert isinstance(make_opponent("rim_avoider"), RimAvoiderBot)
    with pytest.raises(ValueError):
        make_opponent("unknown_bot")

    cfg = SimConfig()
    sim = BeybladePhysics(cfg)
    for name in ("stationary", "chaser", "rim_avoider"):
        bot = make_opponent(name)
        bot.reset(np.random.default_rng(0))
        s = sim.reset(seed=0)
        for idx in (0, 1):
            a = bot.act(s, idx, cfg)
            assert a.shape == (3,)
            assert np.all(np.isfinite(a))
            assert np.all((a >= -1.0) & (a <= 1.0))

    # RimAvoiderBot steers inward when placed near the rim.
    sim._phase = 1
    sim._launched = [True, True]
    sim._pos[1] = np.array([0.85, 0.0], dtype=np.float64)
    sim._vel[1] = np.array([0.5, 0.0], dtype=np.float64)
    sim._pos[0] = np.array([-0.5, 0.0], dtype=np.float64)
    act_rim = RimAvoiderBot().act(sim.get_state(), 1, cfg)
    assert act_rim[0] < -0.5

    # RimAvoiderBot consistently beats StationaryBot head-to-head.
    wins = 0
    for seed in range(10):
        s = sim.reset(seed=seed)
        b0 = RimAvoiderBot()
        b1 = StationaryBot()
        while not s.done:
            s, _ = sim.step(b0.act(s, 0, cfg), b1.act(s, 1, cfg))
        if s.winner == 0:
            wins += 1
    assert wins >= 9


@pytest.mark.parametrize("random_cursor", [False, True])
@pytest.mark.parametrize("name", GREEN_OPPONENTS)
def test_green_opponents_always_launch_green(name: str, random_cursor: bool) -> None:
    config = SimConfig(
        launch_zones=LaunchZones(
            randomize_cursor_start=random_cursor, randomize_cursor_speed=random_cursor
        )
    )
    result = play_matchup(make_opponent(name), StationaryBot(), config, 100, seed=0)
    assert result.green_launches == 100


def test_env_full_rollout_obs_bounds_and_set_opponent() -> None:
    cfg = SimConfig(
        stadium=Stadium(radius=1.0),
        beyblade=Beyblade(),
        launch_zones=LaunchZones(randomize_cursor_start=True),
    )
    env = BeybladeEnv(config=cfg, opponent="stationary")
    try:
        for opp in ("stationary", "chaser", "rim_avoider"):
            env.set_opponent(opp)
            obs, _ = env.reset(seed=5)
            assert env.observation_space.contains(obs)
            rng = np.random.default_rng(11)
            for _ in range(1000):
                action = rng.uniform(-1.0, 1.0, size=3).astype(np.float32)
                obs, reward, terminated, truncated, info = env.step(action)
                assert env.observation_space.contains(obs)
                assert np.all(np.isfinite(obs))
                assert np.isfinite(reward)
                assert isinstance(reward, float)
                assert isinstance(terminated, bool)
                assert isinstance(truncated, bool)
                if terminated or truncated:
                    assert info["is_win"] or info["is_loss"] or info["is_draw"]
                    break
            else:
                pytest.fail(f"Episode against {opp} did not finish within 1000 steps")

        with pytest.raises(ValueError):
            BeybladeEnv(render_mode="invalid")
        with pytest.raises(ValueError):
            env.step(np.array([float("nan"), 0.0, 0.0], dtype=np.float32))
    finally:
        env.close()


def test_mixed_bot_samples_every_opponent_reproducibly() -> None:
    def draws(seed: int) -> list[str]:
        bot = make_opponent("mixed")
        assert isinstance(bot, MixedBot)
        rng = np.random.default_rng(seed)
        names = []
        for _ in range(60):
            bot.reset(rng)
            names.append(type(bot._active).__name__)
        return names

    assert set(draws(0)) == {"StationaryBot", "ChaserBot", "RimAvoiderBot"}
    assert draws(0) == draws(0)


def test_env_render_forwards_collision_events() -> None:
    env = BeybladeEnv(opponent="chaser", render_mode="rgb_array")
    attacker = ChaserBot()
    try:
        env.reset(seed=0)
        env.render()
        done = False
        while not done:
            _, _, terminated, truncated, info = env.step(attacker.act(env._state, 0, env.config))
            env.render()
            if info["beyblade_collisions"] > 0:
                assert env._renderer is not None
                assert env._renderer._collision_flash > 0
                return
            done = terminated or truncated
        pytest.fail("Episode ended without a Beyblade collision")
    finally:
        env.close()


def test_launch_only_env_ends_at_agent_launch() -> None:
    hold = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    fire = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    env = EnvFactory(opponent="stationary", seed=0, launch_only=True)()
    full = BeybladeEnv(opponent="stationary")
    try:
        env.reset(seed=0)
        _, _, terminated, _, _ = env.step(hold)
        assert not terminated
        _, reward, terminated, _, info = env.step(fire)
        assert terminated
        assert info["launch_zone"] == "red"
        assert not (info["is_win"] or info["is_loss"] or info["is_draw"])
        assert reward > 0.0

        full.reset(seed=0)
        _, _, terminated, _, _ = full.step(fire)
        assert not terminated
    finally:
        env.close()
        full.close()


def test_launch_reward_ranks_zones_and_is_paid_once() -> None:
    cfg = SimConfig()

    def launch_reward(cursor: float) -> float:
        sim = BeybladePhysics(cfg)
        sim.reset(seed=0)
        sim._launch_cursor[0] = cursor
        state, events = sim.step([0.0, 0.0, 1.0], [0.0, 0.0, -1.0])
        first = compute_reward(state, events, 0, cfg)
        state, events = sim.step([0.0, 0.0, 1.0], [0.0, 0.0, -1.0])
        assert compute_reward(state, events, 0, cfg) == pytest.approx(0.0)
        return first

    assert launch_reward(0.0) == pytest.approx(cfg.rewards.launch_spin_scale)
    assert launch_reward(0.0) > launch_reward(0.4) > launch_reward(0.9) > 0.0

    # Waiting out the timer pays the least.
    sim = BeybladePhysics(cfg)
    sim.reset(seed=0)
    events = None
    while not sim.get_state().tops[0].launched:
        _, events = sim.step([0.0, 0.0, -1.0], [0.0, 0.0, -1.0])
    assert events is not None
    timeout = compute_reward(sim.get_state(), events, 0, cfg)
    assert timeout == pytest.approx(cfg.rewards.launch_spin_scale * cfg.launch_zones.timeout_spin_ratio)
