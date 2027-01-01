"""Phase 4 PPO curriculum training script (local Mac CPU or Google Colab)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.utils import ConstantSchedule
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv, VecMonitor

from beyblade_rl.config import LaunchZones, SimConfig
from beyblade_rl.env import BeybladeEnv, EnvFactory
from beyblade_rl.opponents import SCRIPTED_OPPONENTS, OpponentPolicy
from beyblade_rl.sb3_utils import load_ppo

_INFO_KEYWORDS = ("is_win", "is_loss", "is_draw", "battle_elapsed")


@dataclass(frozen=True)
class StageSpec:
    """Configuration for a single curriculum training stage."""

    key: str
    name: str
    opponent: str
    randomize_cursor: bool
    learning_rate: float
    timesteps: int
    launch_only: bool = False


@dataclass(frozen=True)
class EvalSummary:
    """Deterministic evaluation metrics for a trained PPO checkpoint."""

    model_path: str
    opponent: str
    randomize_cursor: bool
    episodes: int
    wins: int
    losses: int
    draws: int
    win_rate: float
    loss_rate: float
    draw_rate: float
    mean_reward: float
    mean_battle_elapsed: float
    termination_reasons: dict[str, int]
    launch_zones: dict[str, int]


def _make_config(randomize_cursor: bool) -> SimConfig:
    if not randomize_cursor:
        return SimConfig()
    return SimConfig(
        launch_zones=LaunchZones(
            randomize_cursor_start=True,
            randomize_cursor_speed=True,
        )
    )


def build_vec_env(
    config: SimConfig,
    opponent: OpponentPolicy | str,
    n_envs: int,
    seed: int,
    launch_only: bool = False,
    varied: bool = False,
) -> VecEnv:
    """Build a VecMonitor-wrapped SubprocVecEnv (or DummyVecEnv when n_envs == 1)."""
    factories = [
        EnvFactory(
            config=config, opponent=opponent, seed=seed + i, launch_only=launch_only, varied=varied
        )
        for i in range(n_envs)
    ]
    vec_env: VecEnv
    if n_envs > 1:
        vec_env = SubprocVecEnv(factories, start_method="spawn")
    else:
        vec_env = DummyVecEnv(factories)
    return VecMonitor(vec_env, info_keywords=_INFO_KEYWORDS)


class WinRateEvalCallback(EvalCallback):
    """EvalCallback that also logs win/loss/draw, launch-zone, and duration metrics."""

    def __init__(self, *args: Any, stage_label: str = "", **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._stage_label = stage_label
        self._ep_wins: list[float] = []
        self._ep_losses: list[float] = []
        self._ep_draws: list[float] = []
        self._ep_green: list[float] = []
        self._ep_battle_elapsed: list[float] = []

    def _log_success_callback(self, locals_: dict[str, Any], globals_: dict[str, Any]) -> None:
        super()._log_success_callback(locals_, globals_)
        if not locals_.get("done", False):
            return
        info = locals_.get("info", {})
        self._ep_wins.append(1.0 if info.get("is_win") else 0.0)
        self._ep_losses.append(1.0 if info.get("is_loss") else 0.0)
        self._ep_draws.append(1.0 if info.get("is_draw") else 0.0)
        self._ep_green.append(1.0 if info.get("launch_zone") == "green" else 0.0)
        self._ep_battle_elapsed.append(float(info.get("battle_elapsed", 0.0)))

    def _on_step(self) -> bool:
        should_eval = self.eval_freq > 0 and self.n_calls % self.eval_freq == 0
        if should_eval:
            self._ep_wins.clear()
            self._ep_losses.clear()
            self._ep_draws.clear()
            self._ep_green.clear()
            self._ep_battle_elapsed.clear()

        keep_going = super()._on_step()

        if should_eval and self._ep_wins:
            win_rate = float(np.mean(self._ep_wins))
            loss_rate = float(np.mean(self._ep_losses))
            draw_rate = float(np.mean(self._ep_draws))
            green_rate = float(np.mean(self._ep_green))
            mean_dur = float(np.mean(self._ep_battle_elapsed))

            self.logger.record("eval/win_rate", win_rate)
            self.logger.record("eval/loss_rate", loss_rate)
            self.logger.record("eval/draw_rate", draw_rate)
            self.logger.record("eval/green_launch_rate", green_rate)
            self.logger.record("eval/mean_battle_elapsed", mean_dur)
            self.logger.dump(self.num_timesteps)

            if self.verbose > 0:
                print(
                    f"[{self._stage_label} @ {self.num_timesteps:>8d}] "
                    f"win={win_rate:.1%} loss={loss_rate:.1%} draw={draw_rate:.1%} "
                    f"green={green_rate:.1%} dur={mean_dur:.2f}s"
                )
        return keep_going


def evaluate_model(
    model: PPO,
    model_path: str,
    config: SimConfig,
    opponent: str,
    n_episodes: int = 100,
    seed: int = 10_000,
    deterministic: bool = True,
    varied: bool = False,
) -> EvalSummary:
    """Evaluate a PPO model headlessly over n_episodes."""
    env = BeybladeEnv(config=config, opponent=opponent, varied=varied)
    wins = 0
    losses = 0
    draws = 0
    rewards: list[float] = []
    durations: list[float] = []
    reasons: dict[str, int] = {}
    zones: dict[str, int] = {}

    try:
        for ep in range(n_episodes):
            obs, _ = env.reset(seed=seed + ep)
            ep_reward = 0.0
            done = False
            info: dict[str, Any] = {}
            while not done:
                action, _ = model.predict(obs, deterministic=deterministic)
                obs, reward, terminated, truncated, info = env.step(action)
                ep_reward += float(reward)
                done = terminated or truncated

            if info.get("is_win"):
                wins += 1
            elif info.get("is_loss"):
                losses += 1
            else:
                draws += 1

            rewards.append(ep_reward)
            durations.append(float(info.get("battle_elapsed", 0.0)))
            reason = str(info.get("termination_reason") or "unknown")
            reasons[reason] = reasons.get(reason, 0) + 1
            zone = str(info.get("launch_zone") or "none")
            zones[zone] = zones.get(zone, 0) + 1
    finally:
        env.close()

    total = max(1, n_episodes)
    return EvalSummary(
        model_path=model_path,
        opponent=opponent,
        randomize_cursor=config.launch_zones.randomize_cursor_start,
        episodes=n_episodes,
        wins=wins,
        losses=losses,
        draws=draws,
        win_rate=wins / total,
        loss_rate=losses / total,
        draw_rate=draws / total,
        mean_reward=float(np.mean(rewards)) if rewards else 0.0,
        mean_battle_elapsed=float(np.mean(durations)) if durations else 0.0,
        termination_reasons=dict(sorted(reasons.items())),
        launch_zones=dict(sorted(zones.items())),
    )


def _set_learning_rate(model: PPO, new_lr: float) -> None:
    model.learning_rate = new_lr
    model.lr_schedule = ConstantSchedule(new_lr)
    for param_group in model.policy.optimizer.param_groups:
        param_group["lr"] = new_lr


def build_stages(args: argparse.Namespace) -> list[StageSpec]:
    """Resolve requested curriculum stages from parsed CLI arguments.

    Stage L comes first: in full matches launch decisions are too rare a share of
    the samples for PPO to learn cursor timing, so it trains on launch-only episodes.
    """
    available: dict[str, StageSpec] = {
        "l": StageSpec(
            key="l",
            name="stage_l_launch",
            opponent="stationary",
            randomize_cursor=True,
            learning_rate=args.lr_l,
            timesteps=args.stage_l_steps,
            launch_only=True,
        ),
        "a": StageSpec(
            key="a",
            name="stage_a_stationary",
            opponent="stationary",
            randomize_cursor=True,
            learning_rate=args.lr_a,
            timesteps=args.stage_a_steps,
        ),
        "b": StageSpec(
            key="b",
            name="stage_b_chaser",
            opponent="chaser",
            randomize_cursor=True,
            learning_rate=args.lr_b,
            timesteps=args.stage_b_steps,
        ),
        "c": StageSpec(
            key="c",
            name="stage_c_mixed",
            opponent="mixed",
            randomize_cursor=True,
            learning_rate=args.lr_c,
            timesteps=args.stage_c_steps,
        ),
    }
    keys = [part.strip().lower() for part in args.stages.split(",") if part.strip()]
    if not keys:
        raise ValueError("--stages must include at least one of: l, a, b, c")
    stages: list[StageSpec] = []
    for key in keys:
        if key not in available:
            raise ValueError(f"Unknown stage {key!r}; expected a subset of l,a,b,c")
        stages.append(available[key])
    return stages


def build_arg_parser() -> argparse.ArgumentParser:
    default_envs = min(8, max(4, os.cpu_count() or 4))
    parser = argparse.ArgumentParser(
        description="Train Beyblade RL PPO curriculum (local Mac CPU or Google Colab)."
    )
    parser.add_argument(
        "--n-envs",
        type=int,
        default=default_envs,
        help=f"Number of parallel env workers (default: {default_envs}; use 2 on free Colab).",
    )
    parser.add_argument("--device", default="cpu", help="PyTorch device (default: cpu).")
    parser.add_argument(
        "--save-dir",
        default="models/ppo_curriculum",
        help="Directory for checkpoints and final models.",
    )
    parser.add_argument(
        "--tb-log",
        default="runs/ppo_curriculum",
        help="TensorBoard log directory.",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Optional path to an existing PPO .zip checkpoint to continue training from.",
    )
    parser.add_argument(
        "--stages",
        default="l,c",
        help="Comma-separated curriculum stages to run (default: l,c).",
    )
    parser.add_argument(
        "--varied",
        action="store_true",
        help="Random stadium and Beyblade builds every episode (observation version 2).",
    )
    parser.add_argument("--stage-l-steps", type=int, default=300_000)
    parser.add_argument("--stage-a-steps", type=int, default=150_000)
    parser.add_argument("--stage-b-steps", type=int, default=250_000)
    parser.add_argument("--stage-c-steps", type=int, default=900_000)
    parser.add_argument("--lr-l", type=float, default=3e-4)
    parser.add_argument("--lr-a", type=float, default=3e-4)
    parser.add_argument("--lr-b", type=float, default=2e-4)
    parser.add_argument("--lr-c", type=float, default=1.5e-4)
    parser.add_argument("--n-steps", type=int, default=1024, help="Rollout steps per env.")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.997)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.005)
    parser.add_argument(
        "--eval-freq",
        type=int,
        default=25_000,
        help="Total env timesteps between EvalCallback runs.",
    )
    parser.add_argument(
        "--checkpoint-freq",
        type=int,
        default=50_000,
        help="Total env timesteps between CheckpointCallback saves.",
    )
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--final-eval-episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=None,
        help="PyTorch CPU threads (default: 1 if n_envs > 1 else 4).",
    )
    return parser


def train(args: argparse.Namespace) -> dict[str, Any]:
    if args.n_envs < 1:
        raise ValueError("--n-envs must be >= 1")
    if args.batch_size < 1 or args.n_steps < 1:
        raise ValueError("--batch-size and --n-steps must be >= 1")

    stages = build_stages(args)
    torch_threads = (
        args.torch_threads if args.torch_threads is not None else (1 if args.n_envs > 1 else 4)
    )
    torch.set_num_threads(max(1, torch_threads))

    save_dir = Path(args.save_dir)
    tb_dir = Path(args.tb_log)
    save_dir.mkdir(parents=True, exist_ok=True)
    tb_dir.mkdir(parents=True, exist_ok=True)

    model: PPO | None = None
    last_stage: StageSpec | None = None
    stage_summaries: list[dict[str, Any]] = []

    for idx, stage in enumerate(stages):
        stage_dir = save_dir / stage.name
        ckpt_dir = stage_dir / "checkpoints"
        log_dir = stage_dir / "eval_logs"
        stage_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)

        stage_cfg = _make_config(stage.randomize_cursor)
        train_env = build_vec_env(
            config=stage_cfg,
            opponent=stage.opponent,
            n_envs=args.n_envs,
            seed=args.seed + idx * 1000,
            launch_only=stage.launch_only,
            varied=args.varied,
        )
        eval_env = build_vec_env(
            config=stage_cfg,
            opponent=stage.opponent,
            n_envs=1,
            seed=args.seed + 50_000 + idx * 1000,
            launch_only=stage.launch_only,
            varied=args.varied,
        )

        try:
            if model is None:
                if args.resume is not None:
                    print(f"Resuming PPO from {args.resume} into {stage.name}...")
                    model = load_ppo(
                        args.resume,
                        env=train_env,
                        device=args.device,
                        tensorboard_log=str(tb_dir),
                    )
                    _set_learning_rate(model, stage.learning_rate)
                else:
                    print(f"Initializing new PPO model for {stage.name} on {args.device}...")
                    model = PPO(
                        policy="MlpPolicy",
                        env=train_env,
                        learning_rate=stage.learning_rate,
                        n_steps=args.n_steps,
                        batch_size=args.batch_size,
                        n_epochs=args.n_epochs,
                        gamma=args.gamma,
                        gae_lambda=args.gae_lambda,
                        clip_range=args.clip_range,
                        ent_coef=args.ent_coef,
                        vf_coef=0.5,
                        max_grad_norm=0.5,
                        policy_kwargs={"net_arch": dict(pi=[128, 128], vf=[128, 128])},
                        tensorboard_log=str(tb_dir),
                        device=args.device,
                        seed=args.seed,
                        verbose=1,
                    )
            else:
                model.set_env(train_env)
                _set_learning_rate(model, stage.learning_rate)

            eval_freq_per_env = max(1, args.eval_freq // args.n_envs)
            ckpt_freq_per_env = max(1, args.checkpoint_freq // args.n_envs)

            eval_cb = WinRateEvalCallback(
                eval_env,
                best_model_save_path=str(stage_dir),
                log_path=str(log_dir),
                eval_freq=eval_freq_per_env,
                n_eval_episodes=args.eval_episodes,
                deterministic=True,
                render=False,
                stage_label=stage.name,
                verbose=1,
            )
            ckpt_cb = CheckpointCallback(
                save_freq=ckpt_freq_per_env,
                save_path=str(ckpt_dir),
                name_prefix="ppo",
                verbose=0,
            )

            print(
                f"\n=== Training {stage.name} | opponent={stage.opponent} | "
                f"rand_cursor={stage.randomize_cursor} | steps={stage.timesteps:,} | "
                f"lr={stage.learning_rate} | n_envs={args.n_envs} ==="
            )
            model.learn(
                total_timesteps=stage.timesteps,
                callback=CallbackList([eval_cb, ckpt_cb]),
                tb_log_name="curriculum",
                reset_num_timesteps=(idx == 0 and args.resume is None),
            )

            final_path = stage_dir / "final_model.zip"
            model.save(str(final_path))
            stage_summaries.append(
                {
                    "stage": stage.name,
                    "opponent": stage.opponent,
                    "randomize_cursor": stage.randomize_cursor,
                    "timesteps": stage.timesteps,
                    "learning_rate": stage.learning_rate,
                    "final_model": str(final_path),
                    "best_model": str(stage_dir / "best_model.zip"),
                }
            )
            last_stage = stage
        finally:
            train_env.close()
            eval_env.close()

    assert model is not None and last_stage is not None
    final_stage_dir = save_dir / last_stage.name
    eval_cfg = _make_config(last_stage.randomize_cursor)

    candidates = [final_stage_dir / "final_model.zip"]
    best_stage_path = final_stage_dir / "best_model.zip"
    if best_stage_path.exists():
        candidates.append(best_stage_path)

    eval_opponents = (
        SCRIPTED_OPPONENTS if last_stage.opponent == "mixed" else (last_stage.opponent,)
    )
    eval_results: list[EvalSummary] = []
    worst_evals: list[EvalSummary] = []
    for cand in candidates:
        cand_model = load_ppo(cand, device=args.device)
        cand_evals: list[EvalSummary] = []
        for opponent in eval_opponents:
            summary = evaluate_model(
                model=cand_model,
                model_path=str(cand),
                config=eval_cfg,
                opponent=opponent,
                n_episodes=args.final_eval_episodes,
                seed=args.seed + 10_000,
                deterministic=True,
                varied=args.varied,
            )
            cand_evals.append(summary)
            print(
                f"[FINAL EVAL] {cand.name} vs {opponent} "
                f"(rand_cursor={last_stage.randomize_cursor}, n={summary.episodes}): "
                f"win={summary.win_rate:.1%} loss={summary.loss_rate:.1%} draw={summary.draw_rate:.1%} "
                f"mean_rew={summary.mean_reward:.2f} mean_dur={summary.mean_battle_elapsed:.2f}s "
                f"reasons={summary.termination_reasons} zones={summary.launch_zones}"
            )
        eval_results.extend(cand_evals)
        worst_evals.append(min(cand_evals, key=lambda r: (r.win_rate, r.mean_reward)))

    # Rank candidates by their weakest matchup so one exploited bot cannot hide failures.
    winner_eval = max(worst_evals, key=lambda r: (r.win_rate, r.mean_reward))
    top_best_path = save_dir / "best_model.zip"
    shutil.copy2(winner_eval.model_path, top_best_path)

    report = {
        "n_envs": args.n_envs,
        "device": args.device,
        "seed": args.seed,
        "varied": args.varied,
        "stages": stage_summaries,
        "selected_best_model": str(top_best_path),
        "selected_eval": asdict(winner_eval),
        "all_final_evals": [asdict(r) for r in eval_results],
    }
    summary_path = save_dir / "eval_summary.json"
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved best checkpoint to {top_best_path} (summary: {summary_path})")
    return report


def main() -> None:
    args = build_arg_parser().parse_args()
    train(args)


if __name__ == "__main__":
    main()
