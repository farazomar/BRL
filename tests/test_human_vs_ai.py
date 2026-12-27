"""Phase 6 tests for stadium presets, AI levels, the setup screen, and a full play session."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pygame
import pytest

from beyblade_rl import BeybladePhysics, SimConfig, Stadium
from beyblade_rl.levels import LEVELS
from beyblade_rl.opponents import RimAvoiderBot
from beyblade_rl.renderer import BeybladeRenderer
from beyblade_rl.self_play import play_matchup
from beyblade_rl.setup_screen import _LEVEL_RECTS, _STADIUM_RECTS, _START_RECT, SIZE, SetupScreen
from beyblade_rl.stadiums import STADIUM_PRESETS


def _key(key: int) -> pygame.event.Event:
    return pygame.event.Event(pygame.KEYDOWN, key=key)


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
        assert not LEVELS[name].is_trained_for("fortress")
    assert LEVELS["easy"].is_trained_for("fortress")


def test_setup_screen_keyboard_and_mouse() -> None:
    screen = SetupScreen()
    assert (screen.stadium, screen.level) == ("classic", "hard")
    assert screen.handle_event(_key(pygame.K_LEFT)) is None
    assert screen.stadium == "flat_ring"  # wraps around
    screen.handle_event(_key(pygame.K_TAB))
    screen.handle_event(_key(pygame.K_RIGHT))
    assert (screen.stadium, screen.level) == ("flat_ring", "easy")

    screen.handle_event(_click(_STADIUM_RECTS[2].center))
    screen.handle_event(_click(_LEVEL_RECTS[1].center))
    assert (screen.stadium, screen.level) == ("fortress", "medium")
    assert screen.handle_event(_click((5, 5))) is None
    assert screen.handle_event(_click(_START_RECT.center)) == "start"
    assert screen.handle_event(_key(pygame.K_RETURN)) == "start"
    assert screen.handle_event(_key(pygame.K_ESCAPE)) == "quit"
    assert screen.handle_event(pygame.event.Event(pygame.QUIT)) == "quit"

    surface = pygame.Surface(SIZE)
    screen.draw(surface)
    everything = pygame.Rect((0, 0), SIZE)
    assert all(everything.contains(r) for r in (*_STADIUM_RECTS, *_LEVEL_RECTS, _START_RECT))


def test_full_session_from_setup_to_match_and_back(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent / "scripts"))
    monkeypatch.setattr(sys, "argv", ["play_human.py", "--fps", "100000"])
    play_human = importlib.import_module("play_human")

    states = []
    real_step = BeybladePhysics.step

    def step(self, a0, a1):
        result = real_step(self, a0, a1)
        states.append(result[0])
        return result

    monkeypatch.setattr(BeybladePhysics, "step", step)

    def script():
        yield [_key(pygame.K_RIGHT)]  # Classic -> Four Gates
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
    assert "Four Gates vs hard" in out
    assert "1 matches" in out
    assert next(events, None) is None
