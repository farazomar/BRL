"""Pre-match screen for choosing a stadium and an opponent."""

from __future__ import annotations

import os
from typing import Literal

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame

from beyblade_rl.config import SimConfig
from beyblade_rl.levels import LEVELS
from beyblade_rl.physics import BeybladePhysics
from beyblade_rl.renderer import BeybladeRenderer
from beyblade_rl.stadiums import STADIUM_PRESETS

Outcome = Literal["start", "quit"]

SIZE = (960, 720)  # Matches BeybladeRenderer, so the window does not resize between screens.
_BG = (14, 18, 28)
_PANEL = (20, 25, 38)
_BORDER = (46, 56, 78)
_TEXT = (236, 241, 249)
_MUTED = (156, 170, 196)
_ACCENT = (56, 206, 255)
_GO = (82, 222, 146)
_WARN = (245, 198, 72)

_STADIUM_KEYS = tuple(STADIUM_PRESETS)
_LEVEL_KEYS = tuple(LEVELS)
_STADIUM_RECTS = [pygame.Rect(24 + i * 184, 130, 176, 230) for i in range(len(_STADIUM_KEYS))]
_LEVEL_RECTS = [pygame.Rect(24 + i * 200, 430, 188, 84) for i in range(len(_LEVEL_KEYS))]
_START_RECT = pygame.Rect(660, 430, 276, 84)


class SetupScreen:
    """Keyboard and mouse menu; `stadium` and `level` hold the current choice."""

    def __init__(self, stadium: str = "classic", level: str = "hard") -> None:
        self._stadium = _STADIUM_KEYS.index(stadium)
        self._level = _LEVEL_KEYS.index(level)
        self._section = 0  # 0 = stadium, 1 = opponent
        self._thumbnails: list[pygame.Surface] = []
        self._fonts: dict[int, pygame.font.Font] = {}

    @property
    def stadium(self) -> str:
        return _STADIUM_KEYS[self._stadium]

    @property
    def level(self) -> str:
        return _LEVEL_KEYS[self._level]

    def handle_event(self, event: pygame.event.Event) -> Outcome | None:
        """Apply one input event; return an outcome once the player is done here."""
        if event.type == pygame.QUIT:
            return "quit"
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                return "quit"
            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                return "start"
            if event.key in (pygame.K_TAB, pygame.K_UP, pygame.K_DOWN):
                self._section = 1 - self._section
            elif event.key in (pygame.K_LEFT, pygame.K_RIGHT):
                step = 1 if event.key == pygame.K_RIGHT else -1
                if self._section == 0:
                    self._stadium = (self._stadium + step) % len(_STADIUM_KEYS)
                else:
                    self._level = (self._level + step) % len(_LEVEL_KEYS)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if _START_RECT.collidepoint(event.pos):
                return "start"
            for i, rect in enumerate(_STADIUM_RECTS):
                if rect.collidepoint(event.pos):
                    self._section, self._stadium = 0, i
            for i, rect in enumerate(_LEVEL_RECTS):
                if rect.collidepoint(event.pos):
                    self._section, self._level = 1, i
        return None

    def _make_thumbnails(self) -> list[pygame.Surface]:
        thumbnails = []
        for preset in STADIUM_PRESETS.values():
            config = SimConfig(stadium=preset.stadium)
            renderer = BeybladeRenderer(config, preset=preset)
            frame = renderer.render(BeybladePhysics(config).reset(seed=0), mode="rgb_array")
            assert frame is not None
            arena = pygame.surfarray.make_surface(frame[60:660, 20:620].transpose(1, 0, 2))
            thumbnails.append(pygame.transform.smoothscale(arena, (152, 152)))
        return thumbnails

    def draw(self, surface: pygame.Surface) -> None:
        pygame.font.init()
        if not self._thumbnails:
            self._thumbnails = self._make_thumbnails()

        def text(value: str, pos: tuple[int, int], size: int, color=_TEXT, center=False) -> None:
            if size not in self._fonts:
                self._fonts[size] = pygame.font.SysFont(
                    "menlo,dejavusansmono,monospace", size, bold=size >= 15
                )
            image = self._fonts[size].render(value, True, color)
            x = pos[0] - image.get_width() // 2 if center else pos[0]
            surface.blit(image, (x, pos[1]))

        def card(rect: pygame.Rect, selected: bool, active: bool) -> None:
            pygame.draw.rect(surface, _PANEL, rect, border_radius=10)
            color = (_ACCENT if active else _MUTED) if selected else _BORDER
            pygame.draw.rect(surface, color, rect, width=3 if selected else 1, border_radius=10)

        surface.fill(_BG)
        text("MATCH SETUP", (24, 28), 26)
        text("1  STADIUM", (24, 94), 17, _ACCENT if self._section == 0 else _MUTED)
        for i, preset in enumerate(STADIUM_PRESETS.values()):
            rect = _STADIUM_RECTS[i]
            card(rect, i == self._stadium, self._section == 0)
            surface.blit(self._thumbnails[i], (rect.x + 12, rect.y + 10))
            text(preset.label, (rect.centerx, rect.y + 172), 15, center=True)
            text(preset.description, (rect.centerx, rect.y + 200), 11, _MUTED, center=True)

        text("2  OPPONENT", (24, 394), 17, _ACCENT if self._section == 1 else _MUTED)
        for i, level in enumerate(LEVELS.values()):
            rect = _LEVEL_RECTS[i]
            card(rect, i == self._level, self._section == 1)
            text(level.label, (rect.x + 16, rect.y + 18), 18)
            text(level.description, (rect.x + 16, rect.y + 50), 12, _MUTED)

        pygame.draw.rect(surface, _GO, _START_RECT, border_radius=10)
        text("START", (_START_RECT.centerx, _START_RECT.y + 28), 22, _BG, center=True)

        if not LEVELS[self.level].is_trained_for(self.stadium):
            text("AI not trained for this stadium: expect odd play.", (24, 540), 14, _WARN)
        text(
            "Left/Right: choose    Tab: switch section    Enter: start    Esc: quit",
            (SIZE[0] // 2, 670), 13, _MUTED, center=True,
        )

    def run(self, fps: int = 60) -> Outcome:
        """Show the menu until the player starts a match or quits."""
        pygame.display.init()
        window = pygame.display.set_mode(SIZE)
        pygame.display.set_caption("Beyblade RL — Match Setup")
        clock = pygame.time.Clock()
        while True:
            for event in pygame.event.get():
                outcome = self.handle_event(event)
                if outcome is not None:
                    return outcome
            self.draw(window)
            pygame.display.flip()
            clock.tick(fps)
