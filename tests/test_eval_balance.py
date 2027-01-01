"""Tests for scripts/eval_balance.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from beyblade_rl.builds import BUILD_PRESETS


@pytest.fixture
def balance(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent / "scripts"))
    import eval_balance

    return eval_balance


def _scores(cells: dict[tuple[int, int], float]) -> np.ndarray:
    scores = np.full((4, 4), 0.5)
    for (i, j), value in cells.items():
        scores[i, j], scores[j, i] = value, 1.0 - value
    return scores


def test_averages_ignore_the_mirror_match(balance) -> None:
    scores = _scores({(0, 1): 0.8, (0, 2): 0.6, (0, 3): 0.7})
    assert balance.type_averages(scores) == pytest.approx([0.7, 0.4, 1.4 / 3, 1.3 / 3])


def test_balance_limits(balance) -> None:
    assert balance.is_balanced(_scores({}))
    # A rock-paper-scissors cycle inside both limits.
    assert balance.is_balanced(_scores({(0, 1): 0.68, (1, 2): 0.68, (0, 2): 0.32}))
    # Averages are fine, but one matchup is too one-sided.
    assert not balance.is_balanced(_scores({(0, 1): 0.75, (1, 2): 0.68, (0, 2): 0.32}))
    # No matchup is too one-sided, but the first type's average is 65%.
    assert not balance.is_balanced(_scores({(0, 1): 0.65, (0, 2): 0.65, (0, 3): 0.65}))


def test_table_is_complementary_and_repeatable(balance) -> None:
    scores = balance.balance_table(("easy",), "classic", matches=4, seed=7, workers=1)
    assert scores.shape == (len(BUILD_PRESETS),) * 2
    assert np.allclose(scores + scores.T, 1.0)
    assert np.array_equal(
        scores, balance.balance_table(("easy",), "classic", matches=4, seed=7, workers=2)
    )
    text = balance.format_table(scores)
    assert all(key in text for key in BUILD_PRESETS)


def test_several_pilots_are_averaged_over_every_pair(balance, monkeypatch) -> None:
    value = {("easy", "easy"): 0.2, ("easy", "hard"): 0.4, ("hard", "easy"): 0.6,
             ("hard", "hard"): 1.0}
    seeds = []

    def play(job) -> float:
        seeds.append(job[-1])
        return value[job[2], job[3]]

    monkeypatch.setattr(balance, "_play", play)
    scores = balance.balance_table(("easy", "hard"), "classic", matches=5, seed=100, workers=1)
    assert scores[0, 1] == pytest.approx(0.55)
    assert scores[1, 0] == pytest.approx(0.45)
    assert seeds == [100 + 5 * k for k in range(6 * 4)]  # No match is played twice


def test_builds_stay_with_their_policy_when_sides_swap(balance) -> None:
    from beyblade_rl.config import SimConfig
    from beyblade_rl.levels import LEVELS
    from beyblade_rl.self_play import play_matchup

    a, b = BUILD_PRESETS["bastion"].build, BUILD_PRESETS["marathon"].build
    pilot = LEVELS["easy"]
    forward = play_matchup(pilot.make(), pilot.make(), SimConfig(), 20, 3, (a, b))
    reverse = play_matchup(pilot.make(), pilot.make(), SimConfig(), 20, 3, (b, a))
    # Easy strongly favours Bastion here, whichever argument it is.
    assert forward.wins > forward.losses
    assert reverse.losses > reverse.wins
