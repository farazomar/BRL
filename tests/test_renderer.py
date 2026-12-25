"""Headless smoke tests for BeybladeRenderer and scripts/play_human.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from beyblade_rl import BeybladePhysics, SimConfig
from beyblade_rl.renderer import BeybladeRenderer


def _load_play_human_module():
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "play_human.py"
    spec = importlib.util.spec_from_file_location("play_human", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_world_to_screen_mapping() -> None:
    cfg = SimConfig()
    renderer = BeybladeRenderer(cfg, width=960, height=720)
    cx, cy = renderer.world_to_screen((0.0, 0.0))
    right_x, right_y = renderer.world_to_screen((0.5, 0.0))
    up_x, up_y = renderer.world_to_screen((0.0, 0.5))

    assert cx == 320
    assert cy == 360
    assert right_x > cx
    assert right_y == cy
    assert up_x == cx
    assert up_y < cy  # +y world maps upward (-y screen)


def test_headless_rgb_array_renders_all_phases() -> None:
    cfg = SimConfig()
    sim = BeybladePhysics(cfg)
    renderer = BeybladeRenderer(cfg, width=960, height=720, show_vectors=True)

    # Phase 0: launch meter.
    s0 = sim.reset(seed=0)
    frame_launch = renderer.render(s0, mode="rgb_array")
    assert frame_launch is not None
    assert frame_launch.shape == (720, 960, 3)
    assert frame_launch.dtype == np.uint8
    assert np.std(frame_launch) > 10.0

    # Returned array must be a fresh copy.
    saved_pixel = frame_launch[0, 0].copy()
    frame_launch[0, 0] = 255
    frame_launch_2 = renderer.render(s0, mode="rgb_array")
    assert frame_launch_2 is not None
    assert np.array_equal(frame_launch_2[0, 0], saved_pixel)

    # Transition to Phase 1 and advance a few battle steps with steering.
    sim._launch_cursor[:] = 0.05
    state, ev = sim.step([0.0, 0.0, 1.0], [0.0, 0.0, 1.0])
    assert state.phase == 1
    for _ in range(10):
        state, ev = sim.step([0.8, 0.3, 0.0], [-0.5, 0.5, 0.0])
    frame_battle = renderer.render(
        state,
        events=ev,
        mode="rgb_array",
        hud_info={"P2 BOT": "CHASER", "SCORE": "P1 0 - P2 0"},
    )
    assert frame_battle is not None
    assert frame_battle.shape == (720, 960, 3)
    assert not np.array_equal(frame_launch_2, frame_battle)

    # Done state: match-over banner overlay.
    sim._spin[0] = 0.001
    state_done, ev_done = sim.step([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    assert state_done.done
    frame_done = renderer.render(state_done, events=ev_done, mode="rgb_array")
    assert frame_done is not None
    assert not np.array_equal(frame_battle, frame_done)

    # Reset visuals, invalid mode, and idempotent close.
    renderer.reset_visuals()
    with pytest.raises(ValueError):
        renderer.render(state_done, mode="bogus")  # type: ignore[arg-type]
    renderer.close()
    renderer.close()


def test_play_human_cli_and_opponents() -> None:
    play_human = _load_play_human_module()
    parser = play_human.build_arg_parser()
    args = parser.parse_args(["--opponent", "orbit", "--seed", "7", "--matches", "5", "--randomize-cursor"])
    assert args.opponent == "orbit"
    assert args.seed == 7
    assert args.matches == 5
    assert args.randomize_cursor is True

    cfg = SimConfig()
    sim = BeybladePhysics(cfg)
    for mode in play_human.OPPONENT_MODES:
        s = sim.reset(seed=0)
        a_launch = play_human.choose_opponent_action(s, mode, cfg)
        assert a_launch.shape == (3,)
        assert np.all(np.isfinite(a_launch))
        assert np.all((a_launch >= -1.0) & (a_launch <= 1.0))

        sim._launch_cursor[:] = 0.1
        s, _ = sim.step([0.0, 0.0, 1.0], [0.0, 0.0, 1.0])
        a_battle = play_human.choose_opponent_action(s, mode, cfg)
        assert a_battle.shape == (3,)
        assert np.all(np.isfinite(a_battle))
        assert np.all((a_battle >= -1.0) & (a_battle <= 1.0))

    with pytest.raises(ValueError):
        play_human.choose_opponent_action(sim.get_state(), "invalid", cfg)


def test_human_render_initializes_video_for_event_polling(monkeypatch: pytest.MonkeyPatch) -> None:
    import pygame

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    cfg = SimConfig()
    sim = BeybladePhysics(cfg)
    renderer = BeybladeRenderer(cfg, width=960, height=720)
    try:
        state = sim.reset(seed=0)
        assert renderer.render(state, mode="human") is None
        _ = pygame.event.get()
        _ = pygame.key.get_pressed()
    finally:
        renderer.close()
        pygame.quit()
