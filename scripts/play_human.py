"""Interactive manual playtest script for Beyblade RL (Phase 2)."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame

from beyblade_rl.config import LaunchZones, SimConfig
from beyblade_rl.physics import BeybladePhysics, MatchState
from beyblade_rl.renderer import BeybladeRenderer

OPPONENT_MODES = ("idle", "chaser", "orbit")


@dataclass
class PlaytestStats:
    """Tracks match outcomes across a manual playtest session."""

    matches: int = 0
    p1_wins: int = 0
    p2_wins: int = 0
    draws: int = 0
    reasons: dict[str, int] = field(default_factory=dict)
    durations: list[float] = field(default_factory=list)

    def record(self, state: MatchState) -> None:
        self.matches += 1
        if state.winner == 0:
            self.p1_wins += 1
        elif state.winner == 1:
            self.p2_wins += 1
        else:
            self.draws += 1
        reason = state.termination_reason or "unknown"
        self.reasons[reason] = self.reasons.get(reason, 0) + 1
        self.durations.append(float(state.battle_elapsed))

    def format_summary(self) -> str:
        if self.matches == 0:
            return "Playtest Summary: no completed matches."
        min_d = min(self.durations)
        mean_d = sum(self.durations) / len(self.durations)
        max_d = max(self.durations)
        reason_str = ", ".join(f"{k}={v}" for k, v in sorted(self.reasons.items()))
        return (
            f"Playtest Summary ({self.matches} matches):\n"
            f"  Record: P1 {self.p1_wins} | P2 {self.p2_wins} | Draw {self.draws}\n"
            f"  Outcomes: {reason_str}\n"
            f"  Battle duration: min={min_d:.2f}s  mean={mean_d:.2f}s  max={max_d:.2f}s"
        )


def choose_opponent_action(
    state: MatchState,
    mode: str,
    config: SimConfig,
) -> np.ndarray:
    """Return a finite (3,) action in [-1, 1] for Player 2."""
    if mode not in OPPONENT_MODES:
        raise ValueError(f"Unknown opponent mode {mode!r}, expected one of {OPPONENT_MODES}")

    me = state.tops[1]
    opp = state.tops[0]

    if state.phase == 0:
        if me.launched:
            return np.array([0.0, 0.0, -1.0], dtype=np.float64)
        cursor_abs = abs(me.launch_cursor)
        if mode == "idle":
            threshold = 0.45
        elif mode == "chaser":
            threshold = 0.28
        else:
            threshold = 0.16
        trigger = 1.0 if cursor_abs <= threshold else -1.0
        return np.array([0.0, 0.0, trigger], dtype=np.float64)

    if mode == "idle":
        return np.array([0.0, 0.0, 0.0], dtype=np.float64)

    rel = opp.pos - me.pos
    if mode == "chaser":
        target_vec = rel + 0.10 * opp.vel
        norm = float(np.hypot(target_vec[0], target_vec[1]))
        if norm > 1e-6:
            steer = target_vec / norm
        else:
            steer = np.zeros(2, dtype=np.float64)
        return np.array([steer[0], steer[1], 0.0], dtype=np.float64)

    # Orbit mode: blend chasing with rim avoidance and slight tangential curve.
    r = float(np.hypot(me.pos[0], me.pos[1]))
    rim_limit = config.stadium.radius * 0.72
    if r > rim_limit:
        steer = -me.pos / (r + 1e-9)
    else:
        dist = float(np.hypot(rel[0], rel[1])) + 1e-9
        to_opp = rel / dist
        tangent = np.array([-to_opp[1], to_opp[0]], dtype=np.float64)
        blend = 0.75 * to_opp + 0.45 * tangent
        bnorm = float(np.hypot(blend[0], blend[1])) + 1e-9
        steer = blend / bnorm
    return np.array([steer[0], steer[1], 0.0], dtype=np.float64)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Manual playtest tool for Beyblade RL.")
    parser.add_argument(
        "--opponent",
        choices=OPPONENT_MODES,
        default="chaser",
        help="Player 2 bot mode (default: chaser).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Initial RNG seed; increments after each completed match.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=60,
        help="Target display/loop FPS (default: 60).",
    )
    parser.add_argument(
        "--randomize-cursor",
        action="store_true",
        help="Randomize launch cursor starting position and speed each match.",
    )
    parser.add_argument(
        "--matches",
        type=int,
        default=0,
        help="Optional cap on completed matches (0 = unlimited until ESC/quit).",
    )
    return parser


def _read_human_steer(keys: pygame.key.ScancodeWrapper) -> tuple[float, float]:
    ax = 0.0
    ay = 0.0
    if keys[pygame.K_a] or keys[pygame.K_LEFT]:
        ax -= 1.0
    if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
        ax += 1.0
    if keys[pygame.K_w] or keys[pygame.K_UP]:
        ay += 1.0
    if keys[pygame.K_s] or keys[pygame.K_DOWN]:
        ay -= 1.0
    return ax, ay


def _build_hud_info(
    stats: PlaytestStats,
    recorded_current_match: bool,
    max_matches: int,
    opponent: str,
    seed: int,
) -> dict[str, str]:
    match_num = stats.matches + (0 if recorded_current_match else 1)
    match_str = f"{match_num}/{max_matches}" if max_matches > 0 else str(match_num)
    return {
        "MATCH": match_str,
        "SCORE": f"P1 {stats.p1_wins} - P2 {stats.p2_wins} (D {stats.draws})",
        "P2 BOT": opponent.upper(),
        "SEED": str(seed),
    }


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.fps <= 0:
        raise SystemExit("--fps must be positive")
    if args.matches < 0:
        raise SystemExit("--matches must be >= 0")

    lz = LaunchZones(
        randomize_cursor_start=args.randomize_cursor,
        randomize_cursor_speed=args.randomize_cursor,
    )
    config = SimConfig(launch_zones=lz)
    sim = BeybladePhysics(config)
    renderer = BeybladeRenderer(config, title="Beyblade RL — Manual Playtest")
    clock = pygame.time.Clock()
    stats = PlaytestStats()

    opponent = args.opponent
    seed = args.seed
    state = sim.reset(seed=seed)
    renderer.reset_visuals()
    recorded_current_match = False
    events = None

    # Render initial frame before polling pygame events so the video subsystem is initialized.
    renderer.render(
        state,
        events=events,
        mode="human",
        hud_info=_build_hud_info(stats, recorded_current_match, args.matches, opponent, seed),
    )

    running = True
    try:
        while running:
            space_pressed = False
            restart_requested = False

            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_ESCAPE:
                        running = False
                    elif ev.key == pygame.K_SPACE:
                        space_pressed = True
                    elif ev.key == pygame.K_r:
                        restart_requested = True
                    elif ev.key == pygame.K_v:
                        renderer.show_vectors = not renderer.show_vectors
                    elif ev.key == pygame.K_1:
                        opponent = "idle"
                    elif ev.key == pygame.K_2:
                        opponent = "chaser"
                    elif ev.key == pygame.K_3:
                        opponent = "orbit"

            if not running:
                break

            if restart_requested:
                state = sim.reset(seed=seed)
                renderer.reset_visuals()
                recorded_current_match = False
                events = None
            elif state.done:
                if not recorded_current_match:
                    stats.record(state)
                    recorded_current_match = True
                if space_pressed:
                    if args.matches > 0 and stats.matches >= args.matches:
                        running = False
                    else:
                        seed += 1
                        state = sim.reset(seed=seed)
                        renderer.reset_visuals()
                        recorded_current_match = False
                        events = None
            else:
                keys = pygame.key.get_pressed()
                ax, ay = _read_human_steer(keys)
                trigger = 1.0 if (state.phase == 0 and space_pressed) else -1.0
                a0 = np.array([ax, ay, trigger], dtype=np.float64)
                a1 = choose_opponent_action(state, opponent, config)
                state, events = sim.step(a0, a1)

            renderer.render(
                state,
                events=events,
                mode="human",
                hud_info=_build_hud_info(stats, recorded_current_match, args.matches, opponent, seed),
            )
            clock.tick(args.fps)
    finally:
        renderer.close()
        pygame.quit()
        print(stats.format_summary())


if __name__ == "__main__":
    main()
