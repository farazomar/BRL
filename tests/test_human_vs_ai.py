"""Phase 6 tests for stadium presets, AI levels, the setup screen, and a full play session."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pygame
import pytest

from beyblade_rl import BeybladePhysics, SimConfig, Stadium, levels
from beyblade_rl.builds import BUILD_PRESETS, Build
from beyblade_rl.levels import LEVELS
from beyblade_rl.opponents import RimAvoiderBot
from beyblade_rl.renderer import BeybladeRenderer
from beyblade_rl.self_play import SnapshotBot, play_matchup
from beyblade_rl.setup_screen import (
    _BEY_RECTS,
    _LEVEL_RECTS,
    _RIVAL_RECT,
    _STADIUM_RECTS,
    _START_RECT,
    CUSTOM,
    SIZE,
    SetupScreen,
    _stat_button,
)
from beyblade_rl.stadiums import STADIUM_PRESETS

OLDER_HARD = Path(levels.__file__).parent / "agents" / "hard.npz"


def _key(key: int, mod: int = 0) -> pygame.event.Event:
    return pygame.event.Event(pygame.KEYDOWN, key=key, mod=mod)


def _click(pos: tuple[int, int]) -> pygame.event.Event:
    return pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pos)


def test_presets_are_distinct_and_look_different() -> None:
    assert STADIUM_PRESETS["classic"].stadium == Stadium()
    assert len({p.stadium for p in STADIUM_PRESETS.values()}) == 5
    frames = []
    for preset in STADIUM_PRESETS.values():
        config = SimConfig(stadium=preset.stadium)
        renderer = BeybladeRenderer(config, preset=preset)
        frames.append(renderer.render(BeybladePhysics(config).reset(seed=0), mode="rgb_array"))
    for i, a in enumerate(frames):
        for b in frames[i + 1 :]:
            assert np.mean(np.any(a != b, axis=2)) > 0.05


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("stadium", STADIUM_PRESETS)
def test_every_opponent_finishes_matches_in_every_stadium(stadium: str, level: str) -> None:
    config = SimConfig(stadium=STADIUM_PRESETS[stadium].stadium)
    result = play_matchup(LEVELS[level].make(), RimAvoiderBot(), config, n_matches=4, seed=0)
    assert result.matches == 4


def test_agents_launch_well_and_know_their_stadium() -> None:
    config = SimConfig()
    for name in ("medium", "hard"):
        result = play_matchup(LEVELS[name].make(), LEVELS["easy"].make(), config, 20, seed=0)
        assert result.win_rate >= 0.7
        assert result.green_launches == 20
        assert LEVELS[name].is_trained_for("classic")
    for stadium in STADIUM_PRESETS:
        assert LEVELS["easy"].is_trained_for(stadium)
        assert LEVELS["hard"].is_trained_for(stadium)
        assert LEVELS["medium"].is_trained_for(stadium) == (stadium == "classic")


@pytest.mark.parametrize("stadium", ["fortress", "flat_ring"])
def test_hard_beats_the_older_agent(stadium: str) -> None:
    config = SimConfig(stadium=STADIUM_PRESETS[stadium].stadium)
    hard, older = LEVELS["hard"].make(), SnapshotBot(OLDER_HARD)
    result = play_matchup(hard, older, config, 60, seed=0, builds=None)
    assert result.wins > result.losses  # Draws are common in Flat Ring, so compare directly


@pytest.mark.parametrize("stadium", ["classic", "four_gates", "deep_bowl"])
def test_hard_handles_simple_play_better_than_the_older_agent(stadium: str) -> None:
    # Direct matches are close or lost here, but simple bots often beat the older agent.
    config = SimConfig(stadium=STADIUM_PRESETS[stadium].stadium)
    hard, older = (
        play_matchup(agent, RimAvoiderBot(), config, 60, seed=0, builds=None)
        for agent in (LEVELS["hard"].make(), SnapshotBot(OLDER_HARD))
    )
    assert hard.win_rate > older.win_rate


def test_setup_screen_keyboard_and_mouse() -> None:
    screen = SetupScreen()
    assert (screen.beyblade, screen.stadium, screen.level, screen.rival) == (
        "vanguard", "classic", "hard", "random"
    )
    screen.handle_event(_key(pygame.K_LEFT))
    screen.handle_event(_key(pygame.K_DOWN))
    assert screen.handle_event(_key(pygame.K_LEFT)) is None  # wraps around
    screen.handle_event(_key(pygame.K_TAB))
    screen.handle_event(_key(pygame.K_RIGHT))
    screen.handle_event(_key(pygame.K_TAB))
    screen.handle_event(_key(pygame.K_RIGHT))
    assert (screen.beyblade, screen.stadium, screen.level, screen.rival) == (
        "marathon", "flat_ring", "easy", "striker"
    )
    screen.handle_event(_key(pygame.K_TAB, pygame.KMOD_LSHIFT))  # back to opponent
    screen.handle_event(_key(pygame.K_UP))  # back to stadium
    screen.handle_event(_key(pygame.K_LEFT))
    assert screen.stadium == "deep_bowl"

    screen.handle_event(_click(_BEY_RECTS[0].center))
    screen.handle_event(_click(_STADIUM_RECTS[2].center))
    screen.handle_event(_click(_LEVEL_RECTS[1].center))
    screen.handle_event(_click((_RIVAL_RECT.right - 5, _RIVAL_RECT.centery)))
    assert (screen.beyblade, screen.stadium, screen.level, screen.rival) == (
        "striker", "fortress", "medium", "bastion"
    )
    assert screen.build == BUILD_PRESETS["striker"].build
    assert screen.handle_event(_click((5, 5))) is None
    assert screen.handle_event(_click(_START_RECT.center)) == "start"
    assert screen.handle_event(_key(pygame.K_RETURN)) == "start"
    assert screen.handle_event(_key(pygame.K_ESCAPE)) == "quit"
    assert screen.handle_event(pygame.event.Event(pygame.QUIT)) == "quit"

    screen.draw(pygame.Surface(SIZE))
    rects = [*_BEY_RECTS, *_STADIUM_RECTS, *_LEVEL_RECTS, _RIVAL_RECT, _START_RECT]
    assert all(pygame.Rect((0, 0), SIZE).contains(r) for r in rects)
    assert all(r.collidelist(rects[i + 1 :]) == -1 for i, r in enumerate(rects))


def test_custom_build_editor_enforces_the_point_rule() -> None:
    screen = SetupScreen(beyblade=CUSTOM)
    assert screen.build == Build(5, 5, 5)
    screen.handle_event(_key(pygame.K_1))  # no points left to add
    assert screen.build == Build(5, 5, 5)

    screen.handle_event(_key(pygame.K_3, pygame.KMOD_LSHIFT))
    assert screen.points_left == 1
    assert screen.handle_event(_key(pygame.K_RETURN)) is None  # cannot start yet
    assert screen.handle_event(_click(_START_RECT.center)) is None
    with pytest.raises(ValueError):
        _ = screen.build
    screen.draw(pygame.Surface(SIZE))
    screen.handle_event(_click(_stat_button(0, 1).center))
    assert screen.build == Build(6, 5, 4)
    assert screen.handle_event(_key(pygame.K_RETURN)) == "start"

    for _ in range(20):
        screen.handle_event(_click(_stat_button(1, -1).center))
    for _ in range(20):
        screen.handle_event(_key(pygame.K_1))
    assert screen._custom == [9, 1, 4]  # stats stay within 1-9
    screen.handle_event(_key(pygame.K_LEFT))  # a ready-made one can always start
    assert screen.points_left == 0 and screen.build == BUILD_PRESETS["vanguard"].build
    buttons = [_stat_button(stat, change) for stat in range(3) for change in (-1, 1)]
    assert all(_BEY_RECTS[-1].contains(b) for b in buttons)
    assert all(b.collidelist(buttons[i + 1 :]) == -1 for i, b in enumerate(buttons))


def test_command_line_beyblades(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent / "scripts"))
    play_human = importlib.import_module("play_human")
    parser = play_human.build_arg_parser()
    assert parser.parse_args(["--beyblade", "striker"]).beyblade == ("striker", Build(8, 4, 3))
    assert parser.parse_args(["--beyblade", "6/6/3"]).beyblade == (CUSTOM, Build(6, 6, 3))
    for bad in ("9/9/9", "6/6", "a/b/c", "nope"):
        with pytest.raises(SystemExit):
            parser.parse_args(["--beyblade", bad])
    setup = play_human.MatchSetup()
    picks = [setup.rival_preset(seed) for seed in range(40)]
    assert set(picks) == set(BUILD_PRESETS)
    assert picks == [setup.rival_preset(seed) for seed in range(40)]
    assert play_human.MatchSetup(rival="bastion").rival_preset(3) == "bastion"


def test_full_session_from_setup_to_match_and_back(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent / "scripts"))
    monkeypatch.setattr(sys, "argv", ["play_human.py", "--fps", "100000"])
    play_human = importlib.import_module("play_human")

    states, builds = [], []
    real_step = BeybladePhysics.step

    def step(self, a0, a1):
        result = real_step(self, a0, a1)
        states.append(result[0])
        builds.append(self.builds)
        return result

    monkeypatch.setattr(BeybladePhysics, "step", step)

    def script():
        yield [_click(_BEY_RECTS[0].center)]  # Striker
        yield [_key(pygame.K_DOWN), _key(pygame.K_RIGHT)]  # Classic -> Four Gates
        yield [_click((_RIVAL_RECT.right - 5, _RIVAL_RECT.centery))] * 2  # Bastion
        yield [_key(pygame.K_RETURN)]
        for _ in range(40):  # let the cursor reach the middle, then launch
            yield []
        yield [_key(pygame.K_SPACE)]
        while not states[-1].done:
            yield []
        yield []  # result screen records the match
        yield [_key(pygame.K_m)]  # back to setup, choices kept
        yield [_key(pygame.K_ESCAPE)]

    events = script()
    monkeypatch.setattr(pygame.event, "get", lambda: next(events))
    play_human.main()

    assert states[-1].done and states[-1].tops[0].launch_zone == "green"
    out = capsys.readouterr().out
    assert "Striker 8/4/3 in Four Gates vs hard" in out
    assert set(builds) == {(Build(8, 4, 3), Build(3, 8, 4))}
    assert "1 matches" in out
    assert next(events, None) is None
