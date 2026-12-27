"""Phase 5 round-robin tournament: Elo ratings for self-play generations and scripted bots."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from beyblade_rl.config import LaunchZones, SimConfig
from beyblade_rl.opponents import SCRIPTED_OPPONENTS, OpponentPolicy, make_opponent
from beyblade_rl.self_play import SNAPSHOT_GLOB, SnapshotBot, play_matchup

_ELO_SCALE = 400.0 / np.log(10.0)
_Job = tuple[int, int, str, str, int, int]


def _load(spec: str) -> OpponentPolicy:
    return make_opponent(spec) if spec in SCRIPTED_OPPONENTS else SnapshotBot(spec)


def _play(job: _Job) -> tuple[int, int, int, int, int]:
    i, j, spec_i, spec_j, matches, seed = job
    config = SimConfig(
        launch_zones=LaunchZones(randomize_cursor_start=True, randomize_cursor_speed=True)
    )
    r = play_matchup(_load(spec_i), _load(spec_j), config, matches, seed)
    return i, j, r.wins, r.draws, r.losses


def fit_elo(points: np.ndarray, init: np.ndarray | None = None) -> np.ndarray:
    """Fit order-independent Bradley-Terry ratings (mean 1000) from points[i, j] of i vs j.

    A win is 1 point and a draw 0.5 each. One extra drawn match per pair keeps ratings
    finite when a player wins or loses everything.
    """
    n = len(points)
    prior = 0.5 * (1.0 - np.eye(n))
    pts = points + prior
    games = pts + pts.T
    totals = pts.sum(axis=1)
    strength = np.ones(n) if init is None else np.exp((init - 1000.0) / _ELO_SCALE)
    for _ in range(10_000):
        updated = totals / (games / (strength[:, None] + strength[None, :])).sum(axis=1)
        updated /= np.exp(np.log(updated).mean())
        converged = np.max(np.abs(np.log(updated / strength))) < 1e-7
        strength = updated
        if converged:
            return 1000.0 + _ELO_SCALE * np.log(strength)
    raise RuntimeError("Elo fit did not converge")


def elo_intervals(
    outcomes: np.ndarray, elo: np.ndarray, rng: np.random.Generator, samples: int = 200
) -> np.ndarray:
    """Return 95% bootstrap half-widths; outcomes[i, j] = (wins, draws, losses) for i < j."""
    n = len(elo)
    fits = np.empty((samples, n))
    for s in range(samples):
        points = np.zeros((n, n))
        for i, j in combinations(range(n), 2):
            total = int(outcomes[i, j].sum())
            w, d, l = rng.multinomial(total, outcomes[i, j] / total)
            points[i, j], points[j, i] = w + 0.5 * d, l + 0.5 * d
        fits[s] = fit_elo(points, init=elo)
    return 1.96 * fits.std(axis=0)


def clear_wins(outcomes: np.ndarray) -> np.ndarray:
    """beats[i, j] is True when i outscored j by more than two standard errors."""
    n = len(outcomes)
    beats = np.zeros((n, n), dtype=bool)
    for i, j in combinations(range(n), 2):
        w, d, l = outcomes[i, j]
        total = w + d + l
        diff = (w - l) / total
        stderr = np.sqrt(max((w + l) / total - diff**2, 1.0 / total) / total)
        beats[i, j], beats[j, i] = diff > 2 * stderr, -diff > 2 * stderr
    return beats


def find_cycles(beats: np.ndarray) -> list[tuple[int, int, int]]:
    """Return each rock-paper-scissors triple once, ordered so a beats b beats c beats a."""
    cycles = []
    for a, b, c in combinations(range(len(beats)), 3):
        if beats[a, b] and beats[b, c] and beats[c, a]:
            cycles.append((a, b, c))
        elif beats[a, c] and beats[c, b] and beats[b, a]:
            cycles.append((a, c, b))
    return cycles


def run_tournament(
    players: dict[str, str], matches: int, seed: int, workers: int
) -> dict[str, Any]:
    """Play every pair of players (name -> bot name or snapshot path) and rate them."""
    if len(players) < 2:
        raise ValueError("A tournament needs at least two players")
    if matches < 1 or workers < 1:
        raise ValueError("matches and workers must be >= 1")
    names, specs = list(players), list(players.values())
    n = len(names)
    # Separate seeds per pair, so no pair's luck is shared across the table.
    jobs: list[_Job] = [
        (i, j, specs[i], specs[j], matches, seed + k * matches)
        for k, (i, j) in enumerate(combinations(range(n), 2))
    ]
    if workers == 1:
        results = [_play(job) for job in jobs]
    else:
        with mp.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
            results = list(pool.imap_unordered(_play, jobs))

    outcomes = np.zeros((n, n, 3), dtype=int)
    points = np.zeros((n, n))
    for i, j, w, d, l in results:
        outcomes[i, j], outcomes[j, i] = (w, d, l), (l, d, w)
        points[i, j], points[j, i] = w + 0.5 * d, l + 0.5 * d

    elo = fit_elo(points)
    margin = elo_intervals(outcomes, elo, np.random.default_rng(seed))
    score = points / matches
    beats = clear_wins(outcomes)
    rows = []
    for i in np.argsort(-elo):
        rivals = [j for j in range(n) if j != i]
        worst = min(rivals, key=lambda j: score[i, j])
        rows.append({
            "player": names[i], "elo": float(elo[i]), "elo_margin": float(margin[i]),
            "mean_score": float(score[i, rivals].mean()),
            "worst_rival": names[worst], "worst_score": float(score[i, worst]),
        })
    return {
        "matches_per_pair": matches,
        "seed": seed,
        "players": names,
        "ranking": rows,
        "scores": score.tolist(),
        "clear_wins": beats.tolist(),
        "cycles": [[names[k] for k in cycle] for cycle in find_cycles(beats)],
    }


def format_report(report: dict[str, Any]) -> str:
    names = report["players"]
    lines = [f"{'#':>2} {'player':<12} {'elo':>6} {'+/-':>4} {'score':>6}  worst matchup"]
    for rank, row in enumerate(report["ranking"], 1):
        lines.append(
            f"{rank:>2} {row['player']:<12} {row['elo']:>6.0f} {row['elo_margin']:>4.0f} "
            f"{row['mean_score']:>6.0%}  {row['worst_score']:.0%} vs {row['worst_rival']}"
        )
    lines += ["", "Score of row vs column (draw = half), %:"]
    lines.append(" " * 12 + "".join(f"{name[-4:]:>5}" for name in names))
    for i, name in enumerate(names):
        cells = ["    -" if i == j else f"{100 * v:>5.0f}" for j, v in enumerate(report["scores"][i])]
        lines.append(f"{name:<12}" + "".join(cells))

    gens = [i for i, name in enumerate(names) if name.startswith("gen_")]
    pairs = [(new, old) for old, new in combinations(gens, 2)]
    if pairs:
        beats = report["clear_wins"]
        won = sum(beats[new][old] for new, old in pairs)
        lost = sum(beats[old][new] for new, old in pairs)
        lines += ["", f"Newer vs older generations: {won} clear wins, {lost} clear losses, "
                      f"{len(pairs) - won - lost} too close to call"]
    cycles = report["cycles"]
    lines.append(f"Rock-paper-scissors loops: {len(cycles)}")
    lines += ["  " + " > ".join([*cycle, cycle[0]]) for cycle in cycles[:10]]
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Rank self-play generations by Elo.")
    parser.add_argument("run_dir", nargs="?", default="models/self_play",
                        help="Self-play folder holding gen_*.npz snapshots.")
    parser.add_argument("--matches", type=int, default=200, help="Matches per pair.")
    parser.add_argument("--seed", type=int, default=20_000_000)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--output", default=None, help="Default: RUN_DIR/tournament.json")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    run_dir = Path(args.run_dir)
    snapshots = sorted(run_dir.glob(SNAPSHOT_GLOB))
    if not snapshots:
        raise SystemExit(f"No {SNAPSHOT_GLOB} snapshots in {run_dir}")
    players = {name: name for name in SCRIPTED_OPPONENTS} | {p.stem: str(p) for p in snapshots}
    report = run_tournament(players, args.matches, args.seed, args.workers)
    output = Path(args.output) if args.output else run_dir / "tournament.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(format_report(report))
    print(f"\nSaved {output}")


if __name__ == "__main__":
    main()
