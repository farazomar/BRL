"""Phase 5 tests for snapshot opponents and the self-play trainer."""

from __future__ import annotations

import importlib
import json
import pickle
from pathlib import Path

import numpy as np
import pytest
from stable_baselines3 import PPO

from beyblade_rl import BeybladePhysics, SimConfig
from beyblade_rl.env import BeybladeEnv, build_observation
from beyblade_rl.multi_agent_env import to_player_view, to_world_action
from beyblade_rl.opponents import RimAvoiderBot, StationaryBot
from beyblade_rl.sb3_utils import load_ppo
from beyblade_rl.self_play import PoolBot, SnapshotBot, play_matchup, save_snapshot


def _model(seed: int = 0) -> PPO:
    arch = {"net_arch": dict(pi=[128, 128], vf=[128, 128])}
    return PPO("MlpPolicy", BeybladeEnv(), policy_kwargs=arch, seed=seed, device="cpu")


def test_snapshot_bot_matches_ppo_on_both_sides(tmp_path: Path) -> None:
    model = _model()
    save_snapshot(model, tmp_path / "gen_000.npz")
    bot = SnapshotBot(tmp_path / "gen_000.npz")
    cfg = SimConfig()
    sim = BeybladePhysics(cfg)
    state = sim.reset(seed=0)
    rng = np.random.default_rng(0)
    checked = 0
    while not state.done and checked < 300:
        for side in (0, 1):
            view = to_player_view(build_observation(state, side, cfg), side)
            expected = to_world_action(model.predict(view, deterministic=True)[0], side)
            assert np.allclose(bot.act(state, side, cfg), expected, atol=1e-5)
        state, _ = sim.step(rng.uniform(-1, 1, 3), rng.uniform(-1, 1, 3))
        checked += 1
    assert checked > 50


def test_pool_bot_samples_all_sources_and_sees_new_generations(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        PoolBot(tmp_path).reset(np.random.default_rng(0))
    with pytest.raises(ValueError):
        PoolBot(tmp_path, scripted_prob=0.8, latest_prob=0.5)

    save_snapshot(_model(0), tmp_path / "gen_000.npz")
    bot = pickle.loads(pickle.dumps(PoolBot(tmp_path)))
    rng = np.random.default_rng(0)
    for _ in range(20):
        bot.reset(rng)
    assert set(bot._cache) == {"gen_000.npz"}

    save_snapshot(_model(1), tmp_path / "gen_001.npz")
    save_snapshot(_model(2), tmp_path / "gen_002.npz")
    names = []
    for _ in range(3000):
        bot.reset(rng)
        cached = [name for name, b in bot._cache.items() if b is bot._active]
        names.append(cached[0] if cached else "scripted")
    share = {name: names.count(name) / len(names) for name in set(names)}
    assert share["scripted"] == pytest.approx(0.30, abs=0.04)
    assert share["gen_002.npz"] == pytest.approx(0.35, abs=0.04)
    assert share["gen_000.npz"] == pytest.approx(0.175, abs=0.04)
    assert share["gen_001.npz"] == pytest.approx(0.175, abs=0.04)


def test_pool_bot_plays_fixed_rivals_at_their_share(tmp_path: Path) -> None:
    save_snapshot(_model(0), tmp_path / "gen_000.npz")
    rival = RimAvoiderBot()
    bot = PoolBot(tmp_path, 0.3, 0.25, rivals=(rival,), rival_prob=0.2)
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(3000):
        bot.reset(rng)
        hits += bot._active is rival
    assert hits / 3000 == pytest.approx(0.2, abs=0.03)
    with pytest.raises(ValueError):
        PoolBot(tmp_path, rival_prob=0.2)
    with pytest.raises(ValueError):
        PoolBot(tmp_path, 0.5, 0.4, rivals=(rival,), rival_prob=0.2)


def test_play_matchup_is_consistent_from_both_perspectives() -> None:
    cfg = SimConfig()
    a = play_matchup(RimAvoiderBot(), StationaryBot(), cfg, 20, seed=0)
    assert a.matches == 20
    assert a.win_rate >= 0.9
    assert a == play_matchup(RimAvoiderBot(), StationaryBot(), cfg, 20, seed=0)
    b = play_matchup(StationaryBot(), RimAvoiderBot(), cfg, 20, seed=0)
    assert b.win_rate <= 0.1
    with pytest.raises(ValueError):
        play_matchup(StationaryBot(), StationaryBot(), cfg, 0, seed=0)


def test_train_self_play_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent / "scripts"))
    script = importlib.import_module("train_self_play")
    init = tmp_path / "init.zip"
    _model().save(init)
    out = tmp_path / "sp"
    args = script.build_arg_parser().parse_args(
        ["--init", str(init), "--save-dir", str(out), "--tb-log", str(tmp_path / "tb"),
         "--generations", "2", "--steps-per-gen", "2048", "--n-envs", "2", "--eval-matches", "2",
         "--lr", "1e-4", "--lr-final", "1e-5"]
    )
    report = script.train(args)
    assert [row["generation"] for row in report["history"]] == [0, 1, 2]
    assert set(report["history"][2]["win_rates"]) == {
        "stationary", "chaser", "rim_avoider", "gen_000", "gen_001"
    }
    assert (out / "best_model.zip").exists()
    assert json.loads((out / "summary.json").read_text())["best_generation"] in (1, 2)
    first, last = np.load(out / "gen_000.npz"), np.load(out / "gen_002.npz")
    assert not np.array_equal(first["w0"], last["w0"])
    assert [script.generation_lr(g, 3, 1e-4, 1e-5) for g in (1, 2, 3)] == pytest.approx(
        [1e-4, 5.5e-5, 1e-5]
    )
    assert script.generation_lr(3, 3, 1e-4, None) == 1e-4
    for gen, lr in ((1, 1e-4), (2, 1e-5)):
        saved = load_ppo(out / f"gen_{gen:03d}.zip", device="cpu")
        assert saved.policy.optimizer.param_groups[0]["lr"] == pytest.approx(lr)
    steer_std = load_ppo(out / "gen_002.zip", device="cpu").policy.log_std[:2].detach().exp()
    assert float(steer_std.max()) < 0.4  # starts at 1.0 in _model(), capped to 0.3
    with pytest.raises(FileExistsError):
        script.train(args)
