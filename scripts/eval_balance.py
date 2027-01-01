"""Phase 6 balance check: play every Beyblade type against every other with equal pilots.

With several pilots, every pilot plays every pilot and the scores are averaged, so the result does
not depend on one agent's habits.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
from itertools import combinations, product

import numpy as np

from beyblade_rl.builds import BUILD_PRESETS
from beyblade_rl.config import LaunchZones, SimConfig
from beyblade_rl.self_play import play_matchup
from beyblade_rl.stadiums import STADIUM_PRESETS
from eval_agent import make_policy

TYPE_BAND = (0.40, 0.60)  # Allowed average score of one type against the others
MATCHUP_BAND = (0.30, 0.70)  # Allowed score of any single matchup
_Job = tuple[str, str, str, str, str, int, int]


def _play(job: _Job) -> float:
    """Return the first type's score (win = 1, draw = 0.5) for one pair of pilots."""
    first, second, pilot, rival, stadium, matches, seed = job
    config = SimConfig(
        stadium=STADIUM_PRESETS[stadium].stadium,
        launch_zones=LaunchZones(randomize_cursor_start=True, randomize_cursor_speed=True),
    )
    builds = (BUILD_PRESETS[first].build, BUILD_PRESETS[second].build)
    result = play_matchup(make_policy(pilot), make_policy(rival), config, matches, seed, builds)
    return (result.wins + 0.5 * result.draws) / result.matches


def balance_table(
    pilots: tuple[str, ...], stadium: str, matches: int, seed: int, workers: int
) -> np.ndarray:
    """Return scores[i, j] of type i against type j, in BUILD_PRESETS order.

    `matches` is per matchup and per pair of pilots.
    """
    keys = list(BUILD_PRESETS)
    pairs = list(combinations(range(len(keys)), 2))
    jobs: list[_Job] = [
        (keys[i], keys[j], pilot, rival, stadium, matches, seed + k * matches)
        for k, ((i, j), (pilot, rival)) in enumerate(
            product(pairs, product(pilots, repeat=2))
        )
    ]
    if workers == 1:
        results = [_play(job) for job in jobs]
    else:
        with mp.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
            results = pool.map(_play, jobs)
    scores = np.full((len(keys), len(keys)), 0.5)
    means = np.reshape(results, (len(pairs), -1)).mean(axis=1)
    for (i, j), score in zip(pairs, means):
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
    parser.add_argument("--pilot", nargs="+", default=["hard"],
                        help="Who steers: easy, medium, hard, or snapshot .npz files. With "
                        "several, every pilot plays every pilot and the scores are averaged.")
    parser.add_argument("--stadium", choices=(*STADIUM_PRESETS, "all"), default="classic")
    parser.add_argument("--matches", type=int, default=400, help="Matches per matchup, for each pair of pilots.")
    parser.add_argument("--seed", type=int, default=50_000_000)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.matches < 1 or args.workers < 1:
        raise SystemExit("--matches and --workers must be >= 1")
    stadiums = tuple(STADIUM_PRESETS) if args.stadium == "all" else (args.stadium,)
    for stadium in stadiums:
        scores = balance_table(tuple(args.pilot), stadium, args.matches, args.seed, args.workers)
        verdict = "BALANCED" if is_balanced(scores) else "NOT BALANCED"
        total = args.matches * len(args.pilot) ** 2
        print(f"{stadium}, pilots {', '.join(args.pilot)}, {total} matches per matchup: {verdict}")
        print(format_table(scores) + "\n")


if __name__ == "__main__":
    main()
