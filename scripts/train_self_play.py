"""Phase 5 self-play: train PPO against frozen past generations plus the scripted bots."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path
from typing import Any

import torch

from beyblade_rl.opponents import SCRIPTED_OPPONENTS, make_opponent
from beyblade_rl.sb3_utils import load_ppo
from beyblade_rl.self_play import SNAPSHOT_GLOB, PoolBot, SnapshotBot, play_matchup, save_snapshot
from train_ppo import _make_config, _set_learning_rate, build_vec_env


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Beyblade RL with self-play.")
    parser.add_argument("--init", default="models/ppo_launch/best_model.zip",
                        help="PPO checkpoint that becomes generation 0.")
    parser.add_argument("--save-dir", default="models/self_play")
    parser.add_argument("--tb-log", default="runs/self_play")
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--steps-per-gen", type=int, default=100_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate for the first generation.")
    parser.add_argument("--lr-final", type=float, default=None,
                        help="Rate for the last generation, reached linearly (default: --lr).")
    parser.add_argument("--ent-coef", type=float, default=0.0)
    parser.add_argument("--steer-std", type=float, default=0.3,
                        help="Upper limit on the initial steering noise (std).")
    parser.add_argument("--scripted-prob", type=float, default=0.3,
                        help="Share of matches against scripted bots.")
    parser.add_argument("--latest-prob", type=float, default=0.35,
                        help="Share against the newest generation; the rest use older ones.")
    parser.add_argument("--eval-matches", type=int, default=100, help="Matches per matchup.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    return parser


def generation_lr(gen: int, generations: int, lr: float, lr_final: float | None) -> float:
    """Return the learning rate for 1-based generation `gen`, interpolated linearly."""
    if lr_final is None or generations == 1:
        return lr
    return lr + (lr_final - lr) * (gen - 1) / (generations - 1)


def train(args: argparse.Namespace) -> dict[str, Any]:
    if args.generations < 1:
        raise ValueError("--generations must be >= 1")
    if args.steer_std <= 0.0:
        raise ValueError("--steer-std must be > 0")
    if args.lr <= 0.0 or (args.lr_final is not None and args.lr_final <= 0.0):
        raise ValueError("--lr and --lr-final must be > 0")
    save_dir = Path(args.save_dir)
    if any(save_dir.glob(SNAPSHOT_GLOB)):
        raise FileExistsError(f"{save_dir} already holds a self-play run; pick another --save-dir")
    save_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    config = _make_config(randomize_cursor=True)
    eval_seed = args.seed + 1_000_000
    # Generation 0 must exist before workers start, since they draw from the pool on reset.
    save_snapshot(load_ppo(args.init, device=args.device), save_dir / "gen_000.npz")
    shutil.copy2(args.init, save_dir / "gen_000.zip")

    def evaluate(gen: int) -> dict[str, Any]:
        bot = SnapshotBot(save_dir / f"gen_{gen:03d}.npz")
        rivals: dict[str, Any] = {name: make_opponent(name) for name in SCRIPTED_OPPONENTS}
        if gen > 0:
            rivals["gen_000"] = SnapshotBot(save_dir / "gen_000.npz")
        if gen > 1:
            rivals[f"gen_{gen - 1:03d}"] = SnapshotBot(save_dir / f"gen_{gen - 1:03d}.npz")
        results = {
            name: play_matchup(bot, rival, config, args.eval_matches, eval_seed)
            for name, rival in rivals.items()
        }
        row = {
            "generation": gen,
            "win_rates": {name: r.win_rate for name, r in results.items()},
            "draw_rates": {name: r.draws / r.matches for name, r in results.items()},
            "green_rate": results["stationary"].green_launches / args.eval_matches,
        }
        rates = " ".join(f"{name}={rate:.0%}" for name, rate in row["win_rates"].items())
        print(f"[GEN {gen:03d}] {rates} green={row['green_rate']:.0%}", flush=True)
        return row

    history = [evaluate(0)]
    env = build_vec_env(
        config=config,
        opponent=PoolBot(save_dir, args.scripted_prob, args.latest_prob),
        n_envs=args.n_envs,
        seed=args.seed,
    )
    try:
        model = load_ppo(args.init, env=env, device=args.device, tensorboard_log=args.tb_log)
        model.verbose = 0
        model.set_random_seed(args.seed)
        model.ent_coef = args.ent_coef
        # Snapshots and evals play without noise. With a std near 1 PPO improves only the
        # noisy policy, and the deterministic one it is judged by gets worse.
        with torch.no_grad():
            model.policy.log_std[:2].clamp_(max=math.log(args.steer_std))
        for gen in range(1, args.generations + 1):
            _set_learning_rate(
                model, generation_lr(gen, args.generations, args.lr, args.lr_final)
            )
            model.learn(args.steps_per_gen, tb_log_name="self_play", reset_num_timesteps=gen == 1)
            model.save(save_dir / f"gen_{gen:03d}.zip")
            save_snapshot(model, save_dir / f"gen_{gen:03d}.npz")
            history.append(evaluate(gen))
    finally:
        env.close()

    # Pick the trained generation whose weakest matchup (bots and generation 0) is strongest.
    fixed_rivals = (*SCRIPTED_OPPONENTS, "gen_000")
    best = max(history[1:], key=lambda row: min(row["win_rates"][r] for r in fixed_rivals))
    best_path = save_dir / "best_model.zip"
    shutil.copy2(save_dir / f"gen_{best['generation']:03d}.zip", best_path)
    report = {"args": vars(args), "best_generation": best["generation"], "history": history}
    (save_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Best: generation {best['generation']} -> {best_path}")
    return report


def main() -> None:
    train(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()
