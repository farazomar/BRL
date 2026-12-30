"""Phase 6 balance check: play every Beyblade type against every other with equal pilots."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
from itertools import combinations

import numpy as np

from beyblade_rl.builds import BUILD_PRESETS
from beyblade_rl.config import LaunchZones, SimConfig
from beyblade_rl.levels import LEVELS
from beyblade_rl.self_play import play_matchup
from beyblade_rl.stadiums import STADIUM_PRESETS

TYPE_BAND = (0.40, 0.60)  # Allowed average score of one type against the others
MATCHUP_BAND = (0.30, 0.70)  # Allowed score of any single matchup
_Job = tuple[str, str, str, str, int, int]


def _play(job: _Job) -> float:
    """Return the first type's score (win = 1, draw = 0.5) with the same pilot on both sides."""
    first, second, pilot, stadium, matches, seed = job
    config = SimConfig(
        stadium=STADIUM_PRESETS[stadium].stadium,
        launch_zones=LaunchZones(randomize_cursor_start=True, randomize_cursor_speed=True),
    )
    builds = (BUILD_PRESETS[first].build, BUILD_PRESETS[second].build)
    level = LEVELS[pilot]
    result = play_matchup(level.make(), level.make(), config, matches, seed, builds)
    return (result.wins + 0.5 * result.draws) / result.matches


def balance_table(
    pilot: str, stadium: str, matches: int, seed: int, workers: int
) -> np.ndarray:
    """Return scores[i, j] of type i against type j, in BUILD_PRESETS order."""
    keys = list(BUILD_PRESETS)
    pairs = list(combinations(range(len(keys)), 2))
    jobs: list[_Job] = [
        (keys[i], keys[j], pilot, stadium, matches, seed + k * matches)
        for k, (i, j) in enumerate(pairs)
    ]
    if workers == 1:
        results = [_play(job) for job in jobs]
    else:
        with mp.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
            results = pool.map(_play, jobs)
    scores = np.full((len(keys), len(keys)), 0.5)
    for (i, j), score in zip(pairs, results):
        scores[i, j], scores[j, i] = score, 1.0 - score
    return scores


def type_averages(scores: np.ndarray) -> np.ndarray:
    """Average each type's score over the other types."""
    n = len(scores)
    return (scores.sum(axis=1) - scores.diagonal()) / (n - 1)


def is_balanced(scores: np.ndarray) -> bool:
    averages = type_averages(scores)
    return bool(
        averages.min() >= TYPE_BAND[0]
        and averages.max() <= TYPE_BAND[1]
        and scores.min() >= MATCHUP_BAND[0]
        and scores.max() <= MATCHUP_BAND[1]
    )


def format_table(scores: np.ndarray) -> str:
    keys = list(BUILD_PRESETS)
    lines = [" " * 10 + "".join(f"{k:>10}" for k in keys) + f"{'average':>10}"]
    for i, (key, average) in enumerate(zip(keys, type_averages(scores))):
        cells = "".join(f"{'-' if i == j else f'{v:.0%}':>10}" for j, v in enumerate(scores[i]))
        lines.append(f"{key:<10}{cells}{average:>10.0%}")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check the balance of the Beyblade types.")
    parser.add_argument("--pilot", choices=tuple(LEVELS), default="hard",
                        help="Who steers both Beyblades.")
    parser.add_argument("--stadium", choices=(*STADIUM_PRESETS, "all"), default="classic")
    parser.add_argument("--matches", type=int, default=400, help="Matches per matchup.")
    parser.add_argument("--seed", type=int, default=50_000_000)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.matches < 1 or args.workers < 1:
        raise SystemExit("--matches and --workers must be >= 1")
    stadiums = tuple(STADIUM_PRESETS) if args.stadium == "all" else (args.stadium,)
    for stadium in stadiums:
        scores = balance_table(args.pilot, stadium, args.matches, args.seed, args.workers)
        verdict = "BALANCED" if is_balanced(scores) else "NOT BALANCED"
        print(f"{stadium}, pilot {args.pilot}, {args.matches} matches per matchup: {verdict}")
        print(format_table(scores) + "\n")


if __name__ == "__main__":
    main()
