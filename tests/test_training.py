"""Phase 4 smoke tests for EnvFactory, train_ppo.py, and watch_agent.py."""

from __future__ import annotations

import importlib.util
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from beyblade_rl.config import LaunchZones, SimConfig
from beyblade_rl.env import EnvFactory, make_env_factory


def _load_script(name: str, filename: str):
    script_path = Path(__file__).resolve().parent.parent / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_env_factory_picklable_and_subproc_vec_env() -> None:
    cfg = SimConfig(launch_zones=LaunchZones(randomize_cursor_start=True))
    factory = make_env_factory(config=cfg, opponent="chaser", seed=123)
    restored = pickle.loads(pickle.dumps(factory))
    assert isinstance(restored, EnvFactory)

    vec_env = VecMonitor(
        SubprocVecEnv(
            [
                make_env_factory(config=cfg, opponent="stationary", seed=0),
                make_env_factory(config=cfg, opponent="chaser", seed=1),
            ],
            start_method="spawn",
        ),
        info_keywords=("is_win", "is_loss", "is_draw", "battle_elapsed"),
    )
    try:
        obs = vec_env.reset()
        assert obs.shape == (2, 28)
        actions = np.zeros((2, 3), dtype=np.float32)
        next_obs, rewards, dones, infos = vec_env.step(actions)
        assert next_obs.shape == (2, 28)
        assert rewards.shape == (2,)
        assert dones.shape == (2,)
        assert len(infos) == 2
    finally:
        vec_env.close()


def test_train_ppo_and_watch_agent_smoke(tmp_path: Path) -> None:
    train_ppo = _load_script("train_ppo", "train_ppo.py")
    watch_agent = _load_script("watch_agent", "watch_agent.py")

    save_dir = tmp_path / "models"
    tb_dir = tmp_path / "tb"

    args = train_ppo.build_arg_parser().parse_args(
        [
            "--n-envs", "2",
            "--device", "cpu",
            "--save-dir", str(save_dir),
            "--tb-log", str(tb_dir),
            "--stages", "a,c",
            "--stage-a-steps", "128",
            "--stage-c-steps", "128",
            "--n-steps", "64",
            "--batch-size", "32",
            "--n-epochs", "2",
            "--eval-freq", "128",
            "--checkpoint-freq", "128",
            "--eval-episodes", "2",
            "--final-eval-episodes", "3",
            "--seed", "7",
        ]
    )
    report = train_ppo.train(args)

    best_model = save_dir / "best_model.zip"
    summary_file = save_dir / "eval_summary.json"
    assert best_model.exists()
    assert (save_dir / "stage_a_stationary" / "final_model.zip").exists()
    assert (save_dir / "stage_c_rim_avoider" / "final_model.zip").exists()
    assert list((save_dir / "stage_a_stationary" / "checkpoints").glob("*.zip"))
    assert list((save_dir / "stage_c_rim_avoider" / "checkpoints").glob("*.zip"))
    assert any(tb_dir.rglob("events.out.tfevents.*"))
    assert summary_file.exists()

    parsed = json.loads(summary_file.read_text(encoding="utf-8"))
    assert parsed["selected_eval"]["episodes"] == 3
    assert len(report["stages"]) == 2
    evals = report["all_final_evals"]
    assert {e["opponent"] for e in evals} == {"stationary", "chaser", "rim_avoider"}
    selected = parsed["selected_eval"]
    peers = [e["win_rate"] for e in evals if e["model_path"] == selected["model_path"]]
    assert selected["win_rate"] == min(peers)

    watch_args = watch_agent.build_arg_parser().parse_args(
        [str(best_model), "--opponent", "rim_avoider", "--randomize-cursor", "--episodes", "2", "--headless"]
    )
    assert watch_args.headless is True
    stats = watch_agent.run_headless(
        model_path=watch_args.model_path,
        opponent_name=watch_args.opponent,
        episodes=watch_args.episodes,
        seed=watch_args.seed,
        randomize_cursor=watch_args.randomize_cursor,
        deterministic=True,
    )
    assert stats.episodes == 2
    assert stats.wins + stats.losses + stats.draws == 2
    summary_text = stats.format_summary("Smoke")
    assert "Smoke (2 episodes):" in summary_text

    with pytest.raises(ValueError):
        train_ppo.build_stages(
            train_ppo.build_arg_parser().parse_args(["--stages", "x"])
        )
