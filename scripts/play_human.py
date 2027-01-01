"""Play Beyblade RL against the trained agents or scripted bots."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from typing import Literal

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame

from beyblade_rl.builds import BUILD_PRESETS, Build
from beyblade_rl.config import LaunchZones, SimConfig
from beyblade_rl.levels import LEVELS
from beyblade_rl.physics import BeybladePhysics, MatchState
from beyblade_rl.renderer import BeybladeRenderer
from beyblade_rl.setup_screen import CUSTOM, RANDOM, SetupScreen
from beyblade_rl.stadiums import STADIUM_PRESETS

OPPONENT_MODES = ("idle", "chaser", "orbit")  # Practice bots, command line only

CONTROLS = (
    "SPACE        Launch / Next",
    "WASD/Arrows  Steer in Battle",
    "V            Toggle Vectors",
    "R            Restart Match",
    "M            Match Setup",
    "ESC          Quit & Summary",
)


@dataclass(frozen=True)
class MatchSetup:
    """What the player chose; `beyblade` and `rival` are preset keys, "custom", or "random"."""

    stadium: str = "classic"
    opponent: str = "hard"
    beyblade: str = "vanguard"
    build: Build = BUILD_PRESETS["vanguard"].build
    rival: str = RANDOM

    def rival_preset(self, seed: int) -> str:
        """Return the opponent's Beyblade; a random one depends only on the match seed."""
        if self.rival != RANDOM:
            return self.rival
        return str(np.random.default_rng(seed).choice(list(BUILD_PRESETS)))


def parse_beyblade(text: str) -> tuple[str, Build]:
    """Parse a preset name or a custom ATK/DEF/STA split such as 6/6/3."""
    if text in BUILD_PRESETS:
        return text, BUILD_PRESETS[text].build
    try:
        attack, defense, stamina = (int(part) for part in text.split("/"))
        return CUSTOM, Build(attack, defense, stamina)
    except ValueError as err:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not one of {', '.join(BUILD_PRESETS)} or a 15-point split like 6/6/3"
        ) from err


def _describe(key: str, build: Build) -> str:
    label = "Custom" if key == CUSTOM else BUILD_PRESETS[key].label
    return f"{label} {build.attack}/{build.defense}/{build.stamina}"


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
    parser = argparse.ArgumentParser(
        description="Play Beyblade RL against the AI. A setup screen lets you choose, "
        "unless you name a stadium, opponent, or Beyblade here."
    )
    parser.add_argument(
        "--opponent",
        choices=(*LEVELS, *OPPONENT_MODES),
        default=None,
        help="AI level (easy, medium, hard) or practice bot.",
    )
    parser.add_argument(
        "--stadium", choices=tuple(STADIUM_PRESETS), default=None, help="Stadium preset."
    )
    parser.add_argument(
        "--beyblade",
        type=parse_beyblade,
        default=None,
        metavar="NAME|A/D/S",
        help=f"Your Beyblade: {', '.join(BUILD_PRESETS)}, or a 15-point split like 6/6/3.",
    )
    parser.add_argument(
        "--rival", choices=(RANDOM, *BUILD_PRESETS), default=None, help="The AI's Beyblade."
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
        "OPPONENT": opponent.upper(),
        "SEED": str(seed),
    }


def run_session(args: argparse.Namespace, setup: MatchSetup) -> Literal["setup", "quit"]:
    """Play matches in one stadium until the player quits or returns to the setup screen."""
    opponent = setup.opponent
    preset = STADIUM_PRESETS[setup.stadium]
    lz = LaunchZones(
        randomize_cursor_start=args.randomize_cursor,
        randomize_cursor_speed=args.randomize_cursor,
    )
    config = SimConfig(stadium=preset.stadium, launch_zones=lz)
    sim = BeybladePhysics(config)
    renderer = BeybladeRenderer(
        config, title="Beyblade RL — Human vs. AI", preset=preset, controls=CONTROLS
    )
    clock = pygame.time.Clock()
    stats = PlaytestStats()
    policies = {key: level.make(setup.stadium) for key, level in LEVELS.items()}

    seed = args.seed
    rival = setup.rival_preset(seed)
    state = sim.reset(seed=seed, builds=(setup.build, BUILD_PRESETS[rival].build))
    recorded_current_match = False
    events = None
    outcome: Literal["setup", "quit"] | None = None

    def draw() -> None:
        hud = _build_hud_info(stats, recorded_current_match, args.matches, opponent, seed)
        hud["STADIUM"] = preset.label
        hud["YOU"] = _describe(setup.beyblade, setup.build)
        hud["RIVAL"] = _describe(rival, BUILD_PRESETS[rival].build)
        if opponent in LEVELS and not LEVELS[opponent].is_trained_for(setup.stadium):
            hud["NOTE"] = "AI not trained for this stadium"
        renderer.render(state, events=events, mode="human", hud_info=hud)

    # Render initial frame before polling pygame events so the video subsystem is initialized.
    draw()
    try:
        while outcome is None:
            space_pressed = False
            restart_requested = False

            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    outcome = "quit"
                elif ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_ESCAPE:
                        outcome = "quit"
                    elif ev.key == pygame.K_m:
                        outcome = "setup"
                    elif ev.key == pygame.K_SPACE:
                        space_pressed = True
                    elif ev.key == pygame.K_r:
                        restart_requested = True
                    elif ev.key == pygame.K_v:
                        renderer.show_vectors = not renderer.show_vectors
            if outcome is not None:
                break

            if state.done and not recorded_current_match:
                stats.record(state)
                recorded_current_match = True

            next_match = state.done and space_pressed
            if next_match and 0 < args.matches <= stats.matches:
                outcome = "quit"
                break
            if restart_requested or next_match:
                seed += int(next_match and not restart_requested)
                rival = setup.rival_preset(seed)
                state = sim.reset(seed=seed, builds=(setup.build, BUILD_PRESETS[rival].build))
                renderer.reset_visuals()
                recorded_current_match = False
                events = None
            elif not state.done:
                ax, ay = _read_human_steer(pygame.key.get_pressed())
                trigger = 1.0 if (state.phase == 0 and space_pressed) else -1.0
                a0 = np.array([ax, ay, trigger], dtype=np.float64)
                if opponent in policies:
                    a1 = policies[opponent].act(state, 1, config)
                else:
                    a1 = choose_opponent_action(state, opponent, config)
                state, events = sim.step(a0, a1)

            draw()
            clock.tick(args.fps)
    finally:
        renderer.close()
        you = _describe(setup.beyblade, setup.build)
        print(f"{you} in {preset.label} vs {opponent}\n{stats.format_summary()}")
    return outcome


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.fps <= 0:
        raise SystemExit("--fps must be positive")
    if args.matches < 0:
        raise SystemExit("--matches must be >= 0")

    beyblade, build = args.beyblade or parse_beyblade("vanguard")
    setup = MatchSetup(
        stadium=args.stadium or "classic",
        opponent=args.opponent or "hard",
        beyblade=beyblade,
        build=build,
        rival=args.rival or RANDOM,
    )
    # Naming any choice on the command line skips the first setup screen.
    named = (args.stadium, args.opponent, args.beyblade, args.rival)
    show_setup = all(choice is None for choice in named)
    try:
        while True:
            if show_setup:
                custom = setup.build if setup.beyblade == CUSTOM else Build()
                screen = SetupScreen(
                    setup.stadium,
                    setup.opponent if setup.opponent in LEVELS else "hard",
                    setup.beyblade,
                    setup.rival,
                    (custom.attack, custom.defense, custom.stamina),
                )
                if screen.run(args.fps) == "quit":
                    return
                setup = MatchSetup(
                    screen.stadium, screen.level, screen.beyblade, screen.build, screen.rival
                )
            if run_session(args, setup) == "quit":
                return
            show_setup = True
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
