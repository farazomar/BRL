"""Inspect or benchmark a trained PPO Beyblade agent (GUI or headless)."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np

from beyblade_rl.config import LaunchZones, SimConfig
from beyblade_rl.env import build_observation, compute_reward
from beyblade_rl.opponents import make_opponent
from beyblade_rl.physics import BeybladePhysics, MatchState
from beyblade_rl.sb3_utils import load_ppo


@dataclass
class AgentEvalStats:
    """Aggregated match statistics for watch_agent.py."""

    episodes: int = 0
    wins: int = 0
    losses: int = 0
    draws: int = 0
    rewards: list[float] = field(default_factory=list)
    durations: list[float] = field(default_factory=list)
    reasons: dict[str, int] = field(default_factory=dict)
    zones: dict[str, int] = field(default_factory=dict)

    def record(self, state: MatchState, ep_reward: float) -> None:
        self.episodes += 1
        if state.winner == 0:
            self.wins += 1
        elif state.winner == 1:
            self.losses += 1
        else:
            self.draws += 1
        self.rewards.append(float(ep_reward))
        self.durations.append(float(state.battle_elapsed))
        reason = state.termination_reason or "unknown"
        self.reasons[reason] = self.reasons.get(reason, 0) + 1
        zone = state.tops[0].launch_zone or "none"
        self.zones[zone] = self.zones.get(zone, 0) + 1

    def format_summary(self, label: str) -> str:
        if self.episodes == 0:
            return f"{label}: no completed episodes."
        n = self.episodes
        mean_rew = float(np.mean(self.rewards))
        mean_dur = float(np.mean(self.durations))
        reason_str = ", ".join(f"{k}={v}" for k, v in sorted(self.reasons.items()))
        zone_str = ", ".join(f"{k}={v}" for k, v in sorted(self.zones.items()))
        return (
            f"{label} ({n} episodes):\n"
            f"  Record: W {self.wins} ({self.wins / n:.1%}) | "
            f"L {self.losses} ({self.losses / n:.1%}) | "
            f"D {self.draws} ({self.draws / n:.1%})\n"
            f"  Mean reward: {mean_rew:.2f} | Mean battle duration: {mean_dur:.2f}s\n"
            f"  Outcomes: {reason_str}\n"
            f"  Launch zones (P1): {zone_str}"
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Watch or headlessly evaluate a trained PPO Beyblade agent."
    )
    parser.add_argument(
        "model_path",
        nargs="?",
        default="models/ppo_curriculum/best_model.zip",
        help="Path to the SB3 PPO .zip model.",
    )
    parser.add_argument(
        "--opponent",
        choices=("stationary", "chaser", "rim_avoider"),
        default="rim_avoider",
        help="Scripted opponent for Player 2 (default: rim_avoider).",
    )
    parser.add_argument("--episodes", type=int, default=5, help="Number of episodes to run.")
    parser.add_argument("--fps", type=int, default=60, help="Display FPS in GUI mode.")
    parser.add_argument("--seed", type=int, default=1000, help="Starting RNG seed.")
    parser.add_argument(
        "--randomize-cursor",
        action="store_true",
        help="Randomize launch cursor start and speed each episode.",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample stochastic actions instead of deterministic policy output.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Evaluate without opening a pygame window and print summary stats.",
    )
    return parser


def _make_config(randomize_cursor: bool) -> SimConfig:
    if not randomize_cursor:
        return SimConfig()
    return SimConfig(
        launch_zones=LaunchZones(
            randomize_cursor_start=True,
            randomize_cursor_speed=True,
        )
    )


def run_headless(
    model_path: str,
    opponent_name: str,
    episodes: int,
    seed: int,
    randomize_cursor: bool,
    deterministic: bool,
) -> AgentEvalStats:
    config = _make_config(randomize_cursor)
    model = load_ppo(model_path, device="cpu")
    sim = BeybladePhysics(config)
    opponent = make_opponent(opponent_name)
    stats = AgentEvalStats()

    for ep in range(episodes):
        ep_seed = seed + ep
        state = sim.reset(seed=ep_seed)
        opponent.reset(np.random.default_rng(ep_seed))
        ep_reward = 0.0
        while not state.done:
            obs = build_observation(state, 0, config)
            action, _ = model.predict(obs, deterministic=deterministic)
            opp_action = opponent.act(state, 1, config)
            state, events = sim.step(action, opp_action)
            ep_reward += compute_reward(state, events, 0, config)
        stats.record(state, ep_reward)
    return stats


def _build_hud_info(
    model_name: str,
    opponent_name: str,
    stats: AgentEvalStats,
    episodes: int,
    recorded_current: bool,
    seed: int,
) -> dict[str, str]:
    ep_num = stats.episodes + (0 if recorded_current else 1)
    return {
        "MODEL": model_name,
        "EPISODE": f"{ep_num}/{episodes}" if episodes > 0 else str(ep_num),
        "RECORD": f"W {stats.wins} - L {stats.losses} - D {stats.draws}",
        "P2 BOT": opponent_name.upper(),
        "SEED": str(seed),
    }


def run_gui(
    model_path: str,
    opponent_name: str,
    episodes: int,
    fps: int,
    seed: int,
    randomize_cursor: bool,
    deterministic: bool,
) -> AgentEvalStats:
    import pygame

    from beyblade_rl.renderer import BeybladeRenderer

    config = _make_config(randomize_cursor)
    model = load_ppo(model_path, device="cpu")
    model_name = Path(model_path).name
    sim = BeybladePhysics(config)
    opponent = make_opponent(opponent_name)
    renderer = BeybladeRenderer(
        config,
        title=f"Beyblade RL — Watch {model_name}",
        controls=(
            "SPACE        Next Match",
            "V            Toggle Vectors",
            "R            Replay Match",
            "ESC          Quit & Summary",
        ),
        human_player=False,
    )
    clock = pygame.time.Clock()
    stats = AgentEvalStats()

    current_seed = seed
    state = sim.reset(seed=current_seed)
    opponent.reset(np.random.default_rng(current_seed))
    renderer.reset_visuals()
    ep_reward = 0.0
    recorded_current = False
    events: Any = None

    # Render once before polling pygame events so the display subsystem is initialized.
    renderer.render(
        state,
        events=events,
        mode="human",
        hud_info=_build_hud_info(
            model_name, opponent_name, stats, episodes, recorded_current, current_seed
        ),
    )

    running = True
    try:
        while running:
            next_requested = False
            replay_requested = False
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_ESCAPE:
                        running = False
                    elif ev.key == pygame.K_SPACE:
                        next_requested = True
                    elif ev.key == pygame.K_r:
                        replay_requested = True
                    elif ev.key == pygame.K_v:
                        renderer.show_vectors = not renderer.show_vectors

            if not running:
                break

            if replay_requested:
                state = sim.reset(seed=current_seed)
                opponent.reset(np.random.default_rng(current_seed))
                renderer.reset_visuals()
                ep_reward = 0.0
                recorded_current = False
                events = None
            elif state.done:
                if not recorded_current:
                    stats.record(state, ep_reward)
                    recorded_current = True
                if next_requested:
                    if episodes > 0 and stats.episodes >= episodes:
                        running = False
                    else:
                        current_seed += 1
                        state = sim.reset(seed=current_seed)
                        opponent.reset(np.random.default_rng(current_seed))
                        renderer.reset_visuals()
                        ep_reward = 0.0
                        recorded_current = False
                        events = None
            else:
                obs = build_observation(state, 0, config)
                action, _ = model.predict(obs, deterministic=deterministic)
                opp_action = opponent.act(state, 1, config)
                state, events = sim.step(action, opp_action)
                ep_reward += compute_reward(state, events, 0, config)

            renderer.render(
                state,
                events=events,
                mode="human",
                hud_info=_build_hud_info(
                    model_name, opponent_name, stats, episodes, recorded_current, current_seed
                ),
            )
            clock.tick(fps)
    finally:
        renderer.close()
        pygame.quit()
    return stats


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.episodes < 1 and args.headless:
        raise SystemExit("--episodes must be >= 1 in --headless mode")
    if args.fps <= 0:
        raise SystemExit("--fps must be positive")

    deterministic = not args.stochastic
    if args.headless:
        stats = run_headless(
            model_path=args.model_path,
            opponent_name=args.opponent,
            episodes=args.episodes,
            seed=args.seed,
            randomize_cursor=args.randomize_cursor,
            deterministic=deterministic,
        )
    else:
        stats = run_gui(
            model_path=args.model_path,
            opponent_name=args.opponent,
            episodes=args.episodes,
            fps=args.fps,
            seed=args.seed,
            randomize_cursor=args.randomize_cursor,
            deterministic=deterministic,
        )

    label = f"Agent Eval ({Path(args.model_path).name} vs {args.opponent})"
    print(stats.format_summary(label))


if __name__ == "__main__":
    main()
