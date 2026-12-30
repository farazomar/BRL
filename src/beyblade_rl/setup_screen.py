"""Pre-match screen for choosing Beyblades, a stadium, and an opponent."""

from __future__ import annotations

import os
from typing import Literal

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame

from beyblade_rl.builds import BUILD_POINTS, BUILD_PRESETS, STAT_MAX, STAT_MIN, Build
from beyblade_rl.config import SimConfig
from beyblade_rl.levels import LEVELS
from beyblade_rl.physics import BeybladePhysics
from beyblade_rl.renderer import BeybladeRenderer
from beyblade_rl.stadiums import STADIUM_PRESETS

Outcome = Literal["start", "quit"]

SIZE = (960, 720)  # Matches BeybladeRenderer, so the window does not resize between screens.
CUSTOM = "custom"
RANDOM = "random"

_BG = (14, 18, 28)
_PANEL = (20, 25, 38)
_BORDER = (46, 56, 78)
_TEXT = (236, 241, 249)
_MUTED = (156, 170, 196)
_ACCENT = (56, 206, 255)
_GO = (82, 222, 146)
_WARN = (245, 198, 72)
_STATS = (("ATK", (255, 118, 84)), ("DEF", (56, 206, 255)), ("STA", (82, 222, 146)))
_BEY_COLORS = ((255, 118, 84), (56, 206, 255), (82, 222, 146), (236, 241, 249), (245, 198, 72))

_BEY_KEYS = (*BUILD_PRESETS, CUSTOM)
_STADIUM_KEYS = tuple(STADIUM_PRESETS)
_LEVEL_KEYS = tuple(LEVELS)
_RIVAL_KEYS = (RANDOM, *BUILD_PRESETS)
_BEY_RECTS = [pygame.Rect(24 + i * 184, 92, 176, 176) for i in range(len(_BEY_KEYS))]
_STADIUM_RECTS = [pygame.Rect(24 + i * 184, 312, 176, 178) for i in range(len(_STADIUM_KEYS))]
_LEVEL_RECTS = [pygame.Rect(24 + i * 144, 534, 136, 72) for i in range(len(_LEVEL_KEYS))]
_RIVAL_RECT = pygame.Rect(460, 534, 220, 72)
_START_RECT = pygame.Rect(696, 534, 240, 72)
_SECTIONS = 4  # Your Beyblade, stadium, opponent, opponent's Beyblade


def _stat_button(stat: int, change: int) -> pygame.Rect:
    """Return the - or + button for one stat on the custom card."""
    card = _BEY_RECTS[-1]
    return pygame.Rect(card.x + (116 if change < 0 else 144), card.y + 71 + stat * 27, 22, 22)


class SetupScreen:
    """Keyboard and mouse menu holding the current choices."""

    def __init__(
        self,
        stadium: str = "classic",
        level: str = "hard",
        beyblade: str = "vanguard",
        rival: str = RANDOM,
        custom: tuple[int, int, int] = (5, 5, 5),
    ) -> None:
        self._beyblade = _BEY_KEYS.index(beyblade)
        self._stadium = _STADIUM_KEYS.index(stadium)
        self._level = _LEVEL_KEYS.index(level)
        self._rival = _RIVAL_KEYS.index(rival)
        self._custom = list(custom)
        self._section = 0
        self._thumbnails: list[pygame.Surface] = []
        self._fonts: dict[int, pygame.font.Font] = {}

    @property
    def stadium(self) -> str:
        return _STADIUM_KEYS[self._stadium]

    @property
    def level(self) -> str:
        return _LEVEL_KEYS[self._level]

    @property
    def beyblade(self) -> str:
        return _BEY_KEYS[self._beyblade]

    @property
    def rival(self) -> str:
        """The opponent's preset key, or "random" for a new one each match."""
        return _RIVAL_KEYS[self._rival]

    @property
    def points_left(self) -> int:
        """Unspent custom points; always 0 for a ready-made Beyblade."""
        return BUILD_POINTS - sum(self._custom) if self.beyblade == CUSTOM else 0

    @property
    def build(self) -> Build:
        if self.beyblade == CUSTOM:
            return Build(*self._custom)
        return BUILD_PRESETS[self.beyblade].build

    def _start(self) -> Outcome | None:
        return "start" if self.points_left == 0 else None

    def _change_stat(self, stat: int, change: int) -> None:
        value = self._custom[stat] + change
        if STAT_MIN <= value <= STAT_MAX and sum(self._custom) + change <= BUILD_POINTS:
            self._custom[stat] = value

    def _cycle(self, step: int) -> None:
        if self._section == 0:
            self._beyblade = (self._beyblade + step) % len(_BEY_KEYS)
        elif self._section == 1:
            self._stadium = (self._stadium + step) % len(_STADIUM_KEYS)
        elif self._section == 2:
            self._level = (self._level + step) % len(_LEVEL_KEYS)
        else:
            self._rival = (self._rival + step) % len(_RIVAL_KEYS)

    def handle_event(self, event: pygame.event.Event) -> Outcome | None:
        """Apply one input event; return an outcome once the player is done here."""
        if event.type == pygame.QUIT:
            return "quit"
        if event.type == pygame.KEYDOWN:
            return self._handle_key(event.key, getattr(event, "mod", 0))
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            return self._handle_click(event.pos)
        return None

    def _handle_key(self, key: int, mod: int) -> Outcome | None:
        stat_keys = (pygame.K_1, pygame.K_2, pygame.K_3)
        if key == pygame.K_ESCAPE:
            return "quit"
        if key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
            return self._start()
        if key == pygame.K_DOWN or (key == pygame.K_TAB and not mod & pygame.KMOD_SHIFT):
            self._section = (self._section + 1) % _SECTIONS
        elif key in (pygame.K_UP, pygame.K_TAB):
            self._section = (self._section - 1) % _SECTIONS
        elif key in (pygame.K_LEFT, pygame.K_RIGHT):
            self._cycle(1 if key == pygame.K_RIGHT else -1)
        elif key in stat_keys and self.beyblade == CUSTOM:
            self._change_stat(stat_keys.index(key), -1 if mod & pygame.KMOD_SHIFT else 1)
        return None

    def _handle_click(self, pos: tuple[int, int]) -> Outcome | None:
        if _START_RECT.collidepoint(pos):
            return self._start()
        for i, rect in enumerate(_BEY_RECTS):
            if rect.collidepoint(pos):
                self._section, self._beyblade = 0, i
        for stat in range(3):
            for change in (-1, 1):
                if _stat_button(stat, change).collidepoint(pos):
                    self._change_stat(stat, change)
        for i, rect in enumerate(_STADIUM_RECTS):
            if rect.collidepoint(pos):
                self._section, self._stadium = 1, i
        for i, rect in enumerate(_LEVEL_RECTS):
            if rect.collidepoint(pos):
                self._section, self._level = 2, i
        if _RIVAL_RECT.collidepoint(pos):
            self._section = 3
            self._cycle(-1 if pos[0] < _RIVAL_RECT.centerx else 1)
        return None

    def _make_thumbnails(self) -> list[pygame.Surface]:
        thumbnails = []
        for preset in STADIUM_PRESETS.values():
            config = SimConfig(stadium=preset.stadium)
            renderer = BeybladeRenderer(config, preset=preset)
            frame = renderer.render(BeybladePhysics(config).reset(seed=0), mode="rgb_array")
            assert frame is not None
            arena = pygame.surfarray.make_surface(frame[60:660, 20:620].transpose(1, 0, 2))
            thumbnails.append(pygame.transform.smoothscale(arena, (122, 122)))
        return thumbnails

    def _text(
        self,
        surface: pygame.Surface,
        value: str,
        pos: tuple[int, int],
        size: int,
        color: tuple[int, int, int] = _TEXT,
        center: bool = False,
    ) -> None:
        if size not in self._fonts:
            self._fonts[size] = pygame.font.SysFont(
                "menlo,dejavusansmono,monospace", size, bold=size >= 15
            )
        image = self._fonts[size].render(value, True, color)
        surface.blit(image, (pos[0] - image.get_width() // 2 if center else pos[0], pos[1]))

    def _card(
        self, surface: pygame.Surface, rect: pygame.Rect, selected: bool, section: int
    ) -> None:
        pygame.draw.rect(surface, _PANEL, rect, border_radius=10)
        active = _ACCENT if self._section == section else _MUTED
        pygame.draw.rect(
            surface, active if selected else _BORDER, rect, 3 if selected else 1, border_radius=10
        )

    def _draw_beyblades(self, surface: pygame.Surface) -> None:
        for i, key in enumerate(_BEY_KEYS):
            rect = _BEY_RECTS[i]
            self._card(surface, rect, i == self._beyblade, 0)
            color = _BEY_COLORS[i]
            hub = pygame.Vector2(rect.x + 30, rect.y + 34)
            pygame.draw.circle(surface, color, hub, 17, width=3)
            for k in range(3):
                spoke = pygame.Vector2(14, 0).rotate(120 * k - 30)
                pygame.draw.line(surface, color, hub, hub + spoke, 3)

            if key == CUSTOM:
                label, kind, stats = "Custom", "Your build", tuple(self._custom)
                left = BUILD_POINTS - sum(stats)
                footer = f"{left} points left" if left else Build(*stats).pattern_name.title()
            else:
                preset = BUILD_PRESETS[key]
                label, kind = preset.label, preset.type_label
                stats = (preset.build.attack, preset.build.defense, preset.build.stamina)
                footer = preset.build.pattern_name.title()
            self._text(surface, label, (rect.x + 58, rect.y + 14), 15)
            self._text(surface, kind, (rect.x + 58, rect.y + 36), 12, color)

            bar_width = 34 if key == CUSTOM else 90
            for stat, ((name, bar_color), value) in enumerate(zip(_STATS, stats)):
                y = rect.y + 74 + stat * 27
                self._text(surface, name, (rect.x + 12, y), 12, _MUTED)
                bar = pygame.Rect(rect.x + 44, y + 2, bar_width, 11)
                pygame.draw.rect(surface, _BORDER, bar, border_radius=3)
                bar.width = round(bar_width * value / STAT_MAX)
                pygame.draw.rect(surface, bar_color, bar, border_radius=3)
                self._text(surface, str(value), (rect.x + 50 + bar_width, y), 12)
                if key == CUSTOM:
                    for change, sign in ((-1, "-"), (1, "+")):
                        button = _stat_button(stat, change)
                        pygame.draw.rect(surface, _BORDER, button, border_radius=4)
                        self._text(surface, sign, (button.centerx, button.y + 4), 12, center=True)
            warn = key == CUSTOM and sum(stats) < BUILD_POINTS
            self._text(
                surface, footer, (rect.x + 12, rect.y + 155), 11, _WARN if warn else _MUTED
            )

    def draw(self, surface: pygame.Surface) -> None:
        pygame.font.init()
        if not self._thumbnails:
            self._thumbnails = self._make_thumbnails()

        def heading(value: str, pos: tuple[int, int], section: int) -> None:
            color = _ACCENT if self._section == section else _MUTED
            self._text(surface, value, pos, 16, color)

        surface.fill(_BG)
        self._text(surface, "MATCH SETUP", (24, 18), 24)

        heading("1  YOUR BEYBLADE", (24, 64), 0)
        self._draw_beyblades(surface)

        heading("2  STADIUM", (24, 284), 1)
        for i, preset in enumerate(STADIUM_PRESETS.values()):
            rect = _STADIUM_RECTS[i]
            self._card(surface, rect, i == self._stadium, 1)
            surface.blit(self._thumbnails[i], (rect.x + 27, rect.y + 6))
            self._text(surface, preset.label, (rect.centerx, rect.y + 133), 15, center=True)
            self._text(
                surface, preset.description, (rect.centerx, rect.y + 156), 11, _MUTED, center=True
            )

        heading("3  OPPONENT", (24, 506), 2)
        for i, level in enumerate(LEVELS.values()):
            rect = _LEVEL_RECTS[i]
            self._card(surface, rect, i == self._level, 2)
            self._text(surface, level.label, (rect.x + 14, rect.y + 14), 16)
            self._text(surface, level.description, (rect.x + 14, rect.y + 42), 11, _MUTED)

        heading("4  THEIR BEYBLADE", (460, 506), 3)
        self._card(surface, _RIVAL_RECT, True, 3)
        name = "Random" if self.rival == RANDOM else BUILD_PRESETS[self.rival].label
        kind = (
            "New one each match" if self.rival == RANDOM else BUILD_PRESETS[self.rival].type_label
        )
        middle = _RIVAL_RECT.centerx
        self._text(surface, f"<  {name}  >", (middle, _RIVAL_RECT.y + 14), 16, center=True)
        self._text(surface, kind, (middle, _RIVAL_RECT.y + 42), 11, _MUTED, center=True)

        ready = self.points_left == 0
        pygame.draw.rect(surface, _GO if ready else _BORDER, _START_RECT, border_radius=10)
        self._text(
            surface, "START", (_START_RECT.centerx, _START_RECT.y + 23), 22,
            _BG if ready else _MUTED, center=True,
        )

        if not ready:
            note = f"Spend all {BUILD_POINTS} points to start: {self.points_left} left."
        elif not LEVELS[self.level].is_trained_for(self.stadium):
            note = "AI not trained for this stadium: expect odd play."
        else:
            note = ""
        self._text(surface, note, (24, 624), 13, _WARN)
        if self.beyblade == CUSTOM:
            self._text(
                surface, "Custom build: 1 / 2 / 3 add a point, Shift + 1 / 2 / 3 remove one",
                (SIZE[0] // 2, 656), 13, _MUTED, center=True,
            )
        self._text(
            surface, "Left/Right: choose    Up/Down: switch section    Enter: start    Esc: quit",
            (SIZE[0] // 2, 686), 13, _MUTED, center=True,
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
