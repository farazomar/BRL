"""Phase 6 agent check: win rate against each rival in every stadium, with random builds."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
from multiprocessing.pool import Pool

from beyblade_rl.builds import NEUTRAL_BUILD
from beyblade_rl.config import LaunchZones, SimConfig
from beyblade_rl.levels import LEVELS
from beyblade_rl.opponents import SCRIPTED_OPPONENTS, OpponentPolicy, make_opponent
from beyblade_rl.self_play import MatchupResult, SnapshotBot, play_matchup
from beyblade_rl.stadiums import STADIUM_PRESETS

GATE = 0.75  # Required win rate against each scripted bot in every stadium
_Job = tuple[str, str, str, int, int, bool]


def make_policy(spec: str) -> OpponentPolicy:
    """Build a player from a snapshot path, a level name, or a scripted bot name."""
    if spec.endswith(".npz"):
        return SnapshotBot(spec)
    return LEVELS[spec].make() if spec in LEVELS else make_opponent(spec)


def _play(job: _Job) -> MatchupResult:
    agent, rival, stadium, matches, seed, random_builds = job
    config = SimConfig(
        stadium=STADIUM_PRESETS[stadium].stadium,
        launch_zones=LaunchZones(randomize_cursor_start=True, randomize_cursor_speed=True),
    )
    builds = None if random_builds else (NEUTRAL_BUILD, NEUTRAL_BUILD)
    return play_matchup(make_policy(agent), make_policy(rival), config, matches, seed, builds)


def evaluate_agent(
    agent: str,
    rivals: tuple[str, ...],
    stadiums: tuple[str, ...],
    matches: int,
    seed: int,
    random_builds: bool = True,
    pool: Pool | None = None,
) -> dict[str, dict[str, MatchupResult]]:
    """Return results[stadium][rival] from the agent's side."""
    jobs: list[_Job] = [
        (agent, r, s, matches, seed, random_builds) for s in stadiums for r in rivals
    ]
    played = iter(pool.map(_play, jobs, chunksize=1) if pool else map(_play, jobs))
    return {s: {r: next(played) for r in rivals} for s in stadiums}


def format_table(results: dict[str, dict[str, MatchupResult]]) -> str:
    rivals = list(next(iter(results.values())))
    lines = [" " * 12 + "".join(f"{r[-12:]:>13}" for r in rivals)]
    for stadium, row in results.items():
        lines.append(f"{stadium:<12}" + "".join(f"{row[r].win_rate:>13.0%}" for r in rivals))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check an agent against the scripted bots in every stadium."
    )
    parser.add_argument("agent", nargs="?", default="hard",
                        help="Snapshot .npz, or easy, medium, hard.")
    parser.add_argument("--rivals", nargs="+", default=list(SCRIPTED_OPPONENTS),
                        help="Bot names, levels, or snapshot .npz files.")
    parser.add_argument("--matches", type=int, default=300, help="Matches per cell.")
    parser.add_argument("--seed", type=int, default=80_000_000)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()
    if args.matches < 1 or args.workers < 1:
        raise SystemExit("--matches and --workers must be >= 1")
    with mp.get_context("spawn").Pool(args.workers) as pool:
        results = evaluate_agent(
            args.agent, tuple(args.rivals), tuple(STADIUM_PRESETS), args.matches, args.seed,
            pool=pool,
        )
    print(f"{args.agent}: win rate with random builds, {args.matches} matches per cell")
    print(format_table(results))
    # Other rivals are shown for comparison only; the target covers the scripted bots.
    gated = [r.win_rate for row in results.values() for name, r in row.items()
             if name in SCRIPTED_OPPONENTS]
    if gated:
        verdict = "PASS" if min(gated) >= GATE else "FAIL"
        print(f"Worst against scripted bots: {min(gated):.1%} (target {GATE:.0%}): {verdict}")


if __name__ == "__main__":
    main()
