"""Phase 6 tests for observation version 2, random stadiums and builds, and eval_agent.py."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from beyblade_rl import BeybladePhysics, SimConfig
from beyblade_rl.builds import ALL_BUILDS, BUILD_PRESETS, NEUTRAL_BUILD, Build, random_build
from beyblade_rl.env import (
    OBS_DIM,
    OBS_DIM_V2,
    BeybladeEnv,
    build_observation,
    make_observation_space,
    observation_version,
)
from beyblade_rl.multi_agent_env import to_player_view
from beyblade_rl.opponents import ChaserBot, RimAvoiderBot
from beyblade_rl.self_play import SnapshotBot, play_matchup
from beyblade_rl.stadiums import STADIUM_PRESETS


@pytest.fixture
def scripts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent / "scripts"))


def test_random_builds_cover_presets_and_custom_builds() -> None:
    assert len(set(ALL_BUILDS)) == 61
    rng = np.random.default_rng(0)
    drawn = [random_build(rng) for _ in range(4000)]
    assert set(drawn) == set(ALL_BUILDS)
    presets = {p.build for p in BUILD_PRESETS.values()}
    # Half are presets by choice, plus the few drawn from the full list.
    assert np.mean([b in presets for b in drawn]) == pytest.approx(0.5 + 0.5 * 4 / 61, abs=0.03)


def test_version_2_extends_version_1_and_describes_the_match() -> None:
    striker, bastion = BUILD_PRESETS["striker"].build, BUILD_PRESETS["bastion"].build
    config = SimConfig(stadium=STADIUM_PRESETS["four_gates"].stadium)
    state = BeybladePhysics(config).reset(seed=0, builds=(striker, bastion))
    assert state.builds == (striker, bastion)

    mine, theirs = (build_observation(state, i, config, 2) for i in (0, 1))
    assert mine.shape == (OBS_DIM_V2,)
    assert np.array_equal(mine[:OBS_DIM], build_observation(state, 0, config))
    assert mine[28:31] == pytest.approx([0.75, -0.25, -0.5])  # 8/4/3 around 5
    assert mine[31:34] == pytest.approx([-0.5, 0.75, -0.25])
    assert mine[34:40].tolist() == [1, 0, 0, 0, 1, 0]  # rush, then the rival's anchor
    assert np.array_equal(mine[28:31], theirs[31:34])
    assert np.array_equal(mine[34:37], theirs[37:40])
    # Builds and stadium look the same from either side of the arena.
    assert np.array_equal(to_player_view(theirs, 1)[28:], theirs[28:])

    arenas = set()
    for preset in STADIUM_PRESETS.values():
        cfg = SimConfig(stadium=preset.stadium)
        obs = build_observation(BeybladePhysics(cfg).reset(seed=0), 0, cfg, 2)
        assert make_observation_space(2).contains(obs)
        arenas.add(tuple(obs[40:]))
    assert len(arenas) == len(STADIUM_PRESETS)


def test_observation_version_from_input_size() -> None:
    assert (observation_version(28), observation_version(45)) == (1, 2)
    with pytest.raises(ValueError):
        observation_version(30)


def test_varied_env_is_valid_repeatable_and_varied() -> None:
    env, twin = (BeybladeEnv(opponent="mixed", varied=True) for _ in range(2))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        check_env(env, skip_render_check=True)
    assert not caught, [str(w.message) for w in caught]

    seen = set()
    for seed in range(60):
        obs, _ = env.reset(seed=seed)
        assert np.array_equal(obs, twin.reset(seed=seed)[0])
        assert env._sim.config is env.config
        seen.add((env.config.stadium, env._state.builds))
    assert {stadium for stadium, _ in seen} == {p.stadium for p in STADIUM_PRESETS.values()}
    assert len({builds for _, builds in seen}) > 30
    with pytest.raises(ValueError):
        BeybladeEnv(varied=True, render_mode="rgb_array")


def test_default_env_is_unchanged() -> None:
    env = BeybladeEnv()
    env.reset(seed=0)
    assert env.observation_space.shape == (OBS_DIM,)
    assert env.config == SimConfig()
    assert env._state.builds == (NEUTRAL_BUILD, NEUTRAL_BUILD)


def test_snapshot_bot_reads_its_observation_version(tmp_path: Path) -> None:
    config = SimConfig()
    sim = BeybladePhysics(config)
    # One linear layer that copies the rival's ATK (version 2 only) into the first action.
    weights = np.zeros((3, OBS_DIM_V2), dtype=np.float32)
    weights[0, 31] = 1.0
    np.savez(tmp_path / "v2.npz", w0=weights, b0=np.zeros(3, dtype=np.float32))
    state = sim.reset(seed=0, builds=(NEUTRAL_BUILD, Build(8, 4, 3)))
    assert SnapshotBot(tmp_path / "v2.npz").act(state, 0, config)[0] == pytest.approx(0.75)

    np.savez(tmp_path / "bad.npz", w0=np.zeros((3, 30)), b0=np.zeros(3))
    with pytest.raises(ValueError):
        SnapshotBot(tmp_path / "bad.npz")


def test_random_matchups_are_repeatable_and_differ_from_neutral() -> None:
    def play(builds):
        return play_matchup(RimAvoiderBot(), ChaserBot(), SimConfig(), 30, 0, builds)

    assert play(None) == play(None)
    assert play(None) != play((NEUTRAL_BUILD, NEUTRAL_BUILD))


def test_evaluate_agent_reports_every_cell(scripts: None) -> None:
    from eval_agent import evaluate_agent, format_table

    results = evaluate_agent("chaser", ("stationary", "easy"), ("classic", "fortress"), 4, 0)
    assert list(results) == ["classic", "fortress"]
    assert all(list(row) == ["stationary", "easy"] for row in results.values())
    assert all(r.matches == 4 for row in results.values() for r in row.values())
    assert "fortress" in format_table(results)


def test_varied_training_pipeline_smoke(scripts: None, tmp_path: Path) -> None:
    import train_ppo
    import train_self_play

    common = ["--varied", "--n-envs", "2", "--tb-log", str(tmp_path / "tb")]
    report = train_ppo.train(train_ppo.build_arg_parser().parse_args(
        [*common, "--save-dir", str(tmp_path / "ppo"), "--stage-l-steps", "128",
         "--stage-c-steps", "128", "--n-steps", "64", "--batch-size", "32", "--n-epochs", "1",
         "--eval-freq", "128", "--eval-episodes", "1", "--final-eval-episodes", "1"]
    ))
    report = train_self_play.train(train_self_play.build_arg_parser().parse_args(
        [*common, "--save-dir", str(tmp_path / "sp"), "--init", report["selected_best_model"],
         "--generations", "1", "--steps-per-gen", "2048", "--eval-matches", "1",
         "--rivals", "hard"]
    ))
    row = report["history"][1]
    assert "hard" in row["win_rates"]
    assert row["margin"] <= row["worst"] - 0.75
    assert SnapshotBot(tmp_path / "sp" / "gen_001.npz")._version == 2
