"""Phase 5 tests for the Elo round-robin tournament."""

from __future__ import annotations

import importlib
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def tournament(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent / "scripts"))
    return importlib.import_module("eval_tournament")


def test_fit_elo_recovers_known_ratings(tournament) -> None:
    true = np.array([800.0, 950.0, 1050.0, 1200.0])
    expected = 1.0 / (1.0 + 10 ** ((true[None, :] - true[:, None]) / 400.0))
    np.fill_diagonal(expected, 0.0)
    assert np.allclose(tournament.fit_elo(expected * 100_000), true, atol=0.5)
    # One player winning everything still gets a finite rating.
    sweep = tournament.fit_elo(np.array([[0.0, 100.0], [0.0, 0.0]]))
    assert np.all(np.isfinite(sweep)) and sweep[0] > sweep[1]


def test_intervals_shrink_with_more_matches(tournament) -> None:
    def margin(n: int) -> float:
        outcomes = np.zeros((2, 2, 3), dtype=int)
        outcomes[0, 1], outcomes[1, 0] = (6 * n, 0, 4 * n), (4 * n, 0, 6 * n)
        elo = tournament.fit_elo(np.array([[0.0, 6.0 * n], [4.0 * n, 0.0]]))
        return tournament.elo_intervals(outcomes, elo, np.random.default_rng(0))[0]

    assert margin(100) < 0.5 * margin(10)


def test_clear_wins_and_cycles(tournament) -> None:
    outcomes = np.zeros((4, 4, 3), dtype=int)
    wins = {(0, 1): 80, (1, 2): 80, (0, 2): 20, (0, 3): 52, (1, 3): 52, (2, 3): 52}
    for (i, j), w in wins.items():
        outcomes[i, j], outcomes[j, i] = (w, 0, 100 - w), (100 - w, 0, w)
    beats = tournament.clear_wins(outcomes)
    assert beats[0, 1] and beats[1, 2] and beats[2, 0]
    assert not beats[:, 3].any() and not beats[3, :].any()  # 52-48 is too close to call
    assert tournament.find_cycles(beats) == [(0, 1, 2)]
    ordered = np.triu(np.ones((4, 4), dtype=bool), 1)
    assert tournament.find_cycles(ordered) == []


def test_round_robin_ranks_bots_and_is_worker_independent(tournament) -> None:
    players = {name: name for name in ("stationary", "chaser", "rim_avoider")}
    serial = tournament.run_tournament(players, matches=10, seed=0, workers=1)
    parallel = tournament.run_tournament(players, matches=10, seed=0, workers=2)
    assert serial == parallel
    elo = {row["player"]: row["elo"] for row in serial["ranking"]}
    assert elo["rim_avoider"] > elo["stationary"]
    assert np.mean(list(elo.values())) == pytest.approx(1000.0)
    scores = np.array(serial["scores"])
    for i, j in combinations(range(3), 2):
        assert scores[i, j] + scores[j, i] == pytest.approx(1.0)
    assert "rim_avoider" in tournament.format_report(serial)
    with pytest.raises(ValueError):
        tournament.run_tournament({"chaser": "chaser"}, matches=1, seed=0, workers=1)
