"""Phase 5 tests for the PettingZoo two-player environment."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from pettingzoo.test import parallel_api_test, parallel_seed_test

from beyblade_rl import BeybladePhysics, LaunchZones, SimConfig
from beyblade_rl.env import BeybladeEnv, build_observation
from beyblade_rl.multi_agent_env import AGENTS, BeybladeParallelEnv, to_player_view, to_world_action
from beyblade_rl.opponents import ChaserBot

_RANDOM_CURSOR = SimConfig(
    launch_zones=LaunchZones(randomize_cursor_start=True, randomize_cursor_speed=True)
)


def test_parallel_api_and_seeding() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        parallel_api_test(BeybladeParallelEnv(_RANDOM_CURSOR), num_cycles=2000)
    assert not caught, f"API test warned: {[str(w.message) for w in caught]}"
    parallel_seed_test(lambda: BeybladeParallelEnv(_RANDOM_CURSOR), num_cycles=500)


def test_mirrored_positions_look_identical_to_both_players() -> None:
    cfg = SimConfig()
    sim = BeybladePhysics(cfg)
    sim.reset(seed=0)
    sim._phase = 1
    sim._launched = [True, True]
    sim._spin[:] = [80.0, 80.0]
    sim._pos[:] = [[-0.5, 0.2], [0.5, -0.2]]
    sim._vel[:] = [[0.4, -0.3], [-0.4, 0.3]]
    state = sim.get_state()
    view_0 = to_player_view(build_observation(state, 0, cfg), 0)
    view_1 = to_player_view(build_observation(state, 1, cfg), 1)
    assert np.allclose(view_0, view_1)


def test_same_view_action_keeps_a_mirrored_match_mirrored() -> None:
    env = BeybladeParallelEnv()
    env.reset(seed=0)
    env._sim._phase = 1
    env._sim._launched = [True, True]
    env._sim._spin[:] = [80.0, 80.0]
    act = np.array([0.3, 0.9, 0.0], dtype=np.float32)
    for _ in range(60):
        obs, rewards, terminations, _, _ = env.step({a: act for a in AGENTS})
        assert np.allclose(obs["player_0"], obs["player_1"], atol=1e-5)
        assert rewards["player_0"] == pytest.approx(rewards["player_1"])
        if any(terminations.values()):
            break
    assert np.allclose(env._sim._pos[0], -env._sim._pos[1])
    assert np.linalg.norm(env._sim._pos[0]) > 0.0


def test_player_0_matches_single_agent_env() -> None:
    single = BeybladeEnv(config=_RANDOM_CURSOR, opponent="chaser")
    multi = BeybladeParallelEnv(_RANDOM_CURSOR)
    bot = ChaserBot()
    rng = np.random.default_rng(3)
    obs_s, _ = single.reset(seed=11)
    obs_m, _ = multi.reset(seed=11)
    done = False
    while not done:
        assert np.array_equal(obs_s, obs_m["player_0"])
        act = rng.uniform(-1.0, 1.0, size=3).astype(np.float32)
        bot_act = to_world_action(bot.act(multi._state, 1, multi.config), 1)  # self-inverse
        obs_s, r_s, term_s, trunc_s, info_s = single.step(act)
        obs_m, r_m, term_m, trunc_m, info_m = multi.step({"player_0": act, "player_1": bot_act})
        assert r_s == r_m["player_0"]
        assert (term_s, trunc_s) == (term_m["player_0"], trunc_m["player_0"])
        done = term_s or trunc_s
    assert info_s["is_win"] == info_m["player_0"]["is_win"] == info_m["player_1"]["is_loss"]
    assert multi.agents == []


def test_invalid_actions_and_render() -> None:
    env = BeybladeParallelEnv(render_mode="rgb_array")
    ok = np.zeros(3, dtype=np.float32)
    try:
        env.reset(seed=0)
        with pytest.raises(ValueError):
            env.step({"player_0": ok})
        with pytest.raises(ValueError):
            env.step({"player_0": ok, "player_1": np.array([np.nan, 0.0, 0.0])})
        frame = env.render()
        assert frame is not None and frame.shape == (720, 960, 3)
        with pytest.raises(ValueError):
            BeybladeParallelEnv(render_mode="bogus")
    finally:
        env.close()
