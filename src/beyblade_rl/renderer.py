"""pygame-ce visualization for the 2D Beyblade RL stadium."""

from __future__ import annotations

import math
import os
from collections import deque
from typing import Literal

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame

from beyblade_rl.config import SimConfig, Stadium, ZoneName
from beyblade_rl.physics import MatchState, StepEvents
from beyblade_rl.stadiums import STADIUM_PRESETS, StadiumPreset

RenderMode = Literal["human", "rgb_array"]

# Color palette (dark arena, crisp telemetry).
_BG_COLOR = (14, 18, 28)
_SIDEBAR_BG = (20, 25, 38)
_SIDEBAR_BORDER = (46, 56, 78)
_ARENA_MID = (36, 46, 68)
_CONTOUR_COLOR = (68, 86, 120)
_CENTER_TICK_COLOR = (90, 112, 150)
_WALL_COLOR = (182, 200, 228)
_WALL_SHADOW = (70, 88, 120)
_POCKET_COLOR = (235, 78, 88)
_POCKET_GLOW = (110, 32, 40)

_TEXT_PRIMARY = (236, 241, 249)
_TEXT_SECONDARY = (156, 170, 196)
_TEXT_MUTED = (108, 122, 148)

_PLAYER_COLORS = ((56, 206, 255), (255, 118, 84))
_PLAYER_DARK = ((20, 96, 130), (138, 52, 34))
_PLAYER_NAMES = ("P1", "P2")

_VEC_VEL_COLOR = (84, 232, 138)
_VEC_STEER_COLOR = (255, 212, 74)
_VEC_BOWL_COLOR = (192, 126, 255)

_ZONE_COLORS: dict[ZoneName, tuple[int, int, int]] = {
    "green": (58, 204, 114),
    "yellow": (244, 196, 58),
    "red": (228, 72, 78),
}

_TRAIL_MAXLEN = 28
_SIDEBAR_WIDTH = 320

DEFAULT_CONTROLS = (
    "SPACE        Launch / Next",
    "WASD/Arrows  Steer in Battle",
    "V            Toggle Vectors",
    "R            Restart Match",
    "ESC          Quit & Summary",
)


def _merge_solid_arc_intervals(
    pocket_angles: tuple[float, ...],
    half_angle: float,
) -> list[tuple[float, float]]:
    """Return complementary solid wall angular intervals in [0, 2*pi)."""
    two_pi = 2.0 * math.pi
    if not pocket_angles or half_angle <= 0.0:
        return [(0.0, two_pi)]

    gaps: list[tuple[float, float]] = []
    for angle in pocket_angles:
        start = (angle - half_angle) % two_pi
        end = (angle + half_angle) % two_pi
        if start < end:
            gaps.append((start, end))
        else:
            gaps.append((start, two_pi))
            gaps.append((0.0, end))

    gaps.sort()
    merged_gaps: list[tuple[float, float]] = []
    for gs, ge in gaps:
        if not merged_gaps or gs > merged_gaps[-1][1]:
            merged_gaps.append((gs, ge))
        else:
            merged_gaps[-1] = (merged_gaps[-1][0], max(merged_gaps[-1][1], ge))

    solids: list[tuple[float, float]] = []
    cursor = 0.0
    for gs, ge in merged_gaps:
        if gs > cursor:
            solids.append((cursor, gs))
        cursor = max(cursor, ge)
    if cursor < two_pi:
        solids.append((cursor, two_pi))
    return solids


def _reason_label(reason: str | None) -> str:
    if reason is None:
        return "UNKNOWN"
    return reason.replace("_", " ").upper()


class BeybladeRenderer:
    """Renders stadium contours, launch meter, spin bars, and force vectors."""

    def __init__(
        self,
        config: SimConfig,
        width: int = 960,
        height: int = 720,
        show_vectors: bool = True,
        title: str = "Beyblade RL",
        preset: StadiumPreset | None = None,
        controls: tuple[str, ...] = DEFAULT_CONTROLS,
        human_player: bool = True,
    ) -> None:
        """`preset` sets the arena colours; `human_player` shows launch and steering hints."""
        if width < 640 or height < 480:
            raise ValueError(f"Window must be at least 640x480, got {width}x{height}")
        self.config = config
        self.width = width
        self.height = height
        self.show_vectors = show_vectors
        self.title = title
        self._preset = preset if preset is not None else STADIUM_PRESETS["classic"]
        self._controls = controls
        self._human_player = human_player

        self._sidebar_x = width - _SIDEBAR_WIDTH
        arena_w = self._sidebar_x
        self._arena_cx = arena_w // 2
        self._arena_cy = height // 2
        self._arena_radius_px = int(min(arena_w, height) * 0.42)
        self._scale = self._arena_radius_px / self.config.stadium.radius

        self._screen: pygame.Surface | None = None
        self._offscreen: pygame.Surface | None = None
        self._display_initialized = False
        self._fonts_initialized = False

        self._font_title: pygame.font.Font | None = None
        self._font_large: pygame.font.Font | None = None
        self._font_med: pygame.font.Font | None = None
        self._font_small: pygame.font.Font | None = None
        self._font_tiny: pygame.font.Font | None = None

        self._trails: tuple[deque[tuple[float, float]], deque[tuple[float, float]]] = (
            deque(maxlen=_TRAIL_MAXLEN),
            deque(maxlen=_TRAIL_MAXLEN),
        )
        self._rotor_angles: list[float] = [0.0, 0.0]
        self._flash_timers: list[int] = [0, 0]
        self._collision_flash: int = 0
        self._last_step_count: int = -1

        self._solid_arcs = _merge_solid_arc_intervals(
            self.config.stadium.knockout_pocket_angles,
            self.config.stadium.pocket_half_angle,
        )

    def world_to_screen(self, pos: np.ndarray | tuple[float, float]) -> tuple[int, int]:
        """Convert world coordinates (origin center, +y up) to pixel coordinates."""
        x = float(pos[0])
        y = float(pos[1])
        return (
            int(round(self._arena_cx + x * self._scale)),
            int(round(self._arena_cy - y * self._scale)),
        )

    def reset_visuals(self) -> None:
        """Clear trails, rotor spin angles, and collision flashes."""
        self._trails[0].clear()
        self._trails[1].clear()
        self._rotor_angles = [0.0, 0.0]
        self._flash_timers = [0, 0]
        self._collision_flash = 0
        self._last_step_count = -1

    def _ensure_fonts(self) -> None:
        if self._fonts_initialized:
            return
        pygame.font.init()
        self._font_title = pygame.font.SysFont("menlo,dejavusansmono,monospace", 20, bold=True)
        self._font_large = pygame.font.SysFont("menlo,dejavusansmono,monospace", 28, bold=True)
        self._font_med = pygame.font.SysFont("menlo,dejavusansmono,monospace", 15, bold=True)
        self._font_small = pygame.font.SysFont("menlo,dejavusansmono,monospace", 13)
        self._font_tiny = pygame.font.SysFont("menlo,dejavusansmono,monospace", 11)
        self._fonts_initialized = True

    def _ensure_surface(self, mode: RenderMode) -> pygame.Surface:
        self._ensure_fonts()
        if mode == "human":
            if not self._display_initialized:
                pygame.display.init()
                self._screen = pygame.display.set_mode((self.width, self.height))
                pygame.display.set_caption(self.title)
                self._display_initialized = True
            assert self._screen is not None
            return self._screen

        if self._offscreen is None:
            self._offscreen = pygame.Surface((self.width, self.height))
        return self._offscreen

    def _update_visual_state(self, state: MatchState, events: StepEvents | None) -> None:
        if state.step_count < self._last_step_count:
            self.reset_visuals()
        if state.step_count == self._last_step_count:
            return
        self._last_step_count = state.step_count

        if state.phase == 0:
            self._trails[0].clear()
            self._trails[1].clear()
        else:
            for i in range(2):
                if not state.tops[i].ring_out:
                    self._trails[i].append((float(state.tops[i].pos[0]), float(state.tops[i].pos[1])))
                spin_norm = state.tops[i].spin / self.config.beyblade.max_spin
                self._rotor_angles[i] += 0.35 + 1.45 * spin_norm

        for i in range(2):
            if self._flash_timers[i] > 0:
                self._flash_timers[i] -= 1
        if self._collision_flash > 0:
            self._collision_flash -= 1

        if events is not None:
            if events.beyblade_collisions > 0:
                self._collision_flash = 8
                self._flash_timers[0] = 6
                self._flash_timers[1] = 6
            for i in range(2):
                if events.wall_collisions[i] > 0:
                    self._flash_timers[i] = max(self._flash_timers[i], 6)

    def render(
        self,
        state: MatchState,
        events: StepEvents | None = None,
        mode: RenderMode = "human",
        hud_info: dict[str, str] | None = None,
    ) -> np.ndarray | None:
        """Render the match state to a window (`human`) or RGB array (`rgb_array`)."""
        if mode not in ("human", "rgb_array"):
            raise ValueError(f"Unsupported render mode: {mode!r}")

        surface = self._ensure_surface(mode)
        self._update_visual_state(state, events)

        surface.fill(_BG_COLOR)
        self._draw_stadium(surface)
        self._draw_trails(surface)
        self._draw_tops(surface, state)
        if self.show_vectors and state.phase == 1:
            self._draw_vectors(surface, state)
            self._draw_vector_legend(surface)
        self._draw_sidebar(surface, state, hud_info)
        if state.done:
            self._draw_match_over_overlay(surface, state)

        if mode == "human":
            pygame.display.flip()
            return None

        return pygame.surfarray.array3d(surface).transpose(1, 0, 2).copy()

    def _draw_stadium(self, surface: pygame.Surface) -> None:
        cx, cy, rad = self._arena_cx, self._arena_cy, self._arena_radius_px
        stadium = self.config.stadium

        # Subtle collision halo on rim outer ring.
        if self._collision_flash > 0:
            alpha_glow = min(1.0, self._collision_flash / 8.0)
            glow_color = (
                int(60 + 110 * alpha_glow),
                int(70 + 100 * alpha_glow),
                int(95 + 60 * alpha_glow),
            )
            pygame.draw.circle(surface, glow_color, (cx, cy), rad + 10, width=3)

        # Concave bowl radial shading (darker outer lip -> lighter center basin).
        rim, center = self._preset.rim_color, self._preset.center_color
        layers = 14
        for idx in range(layers):
            t = idx / (layers - 1)
            r = int(rad * (1.0 - t * 0.88))
            color = (
                int(rim[0] + (center[0] - rim[0]) * t),
                int(rim[1] + (center[1] - rim[1]) * t),
                int(rim[2] + (center[2] - rim[2]) * t),
            )
            pygame.draw.circle(surface, color, (cx, cy), r)

        # Concentric contour rings (closer together in a steeper bowl) and center crosshair.
        rings = max(1, round(4 * stadium.bowl_stiffness / Stadium.bowl_stiffness))
        for k in range(1, rings + 1):
            pygame.draw.circle(
                surface, _CONTOUR_COLOR, (cx, cy), int(rad * k / (rings + 1)), width=1
            )
        cross = int(rad * 0.08)
        pygame.draw.line(surface, _CENTER_TICK_COLOR, (cx - cross, cy), (cx + cross, cy), 1)
        pygame.draw.line(surface, _CENTER_TICK_COLOR, (cx, cy - cross), (cx, cy + cross), 1)

        # Knockout pocket openings.
        arc_rect = pygame.Rect(cx - rad - 4, cy - rad - 4, (rad + 4) * 2, (rad + 4) * 2)
        pocket_rect = pygame.Rect(cx - rad - 2, cy - rad - 2, (rad + 2) * 2, (rad + 2) * 2)
        for angle in stadium.knockout_pocket_angles:
            a0 = angle - stadium.pocket_half_angle
            a1 = angle + stadium.pocket_half_angle
            pygame.draw.arc(surface, _POCKET_GLOW, arc_rect, a0, a1, width=10)
            pygame.draw.arc(surface, _POCKET_COLOR, pocket_rect, a0, a1, width=3)
            # Pocket boundary ticks and "KO" marker.
            for edge_angle in (a0, a1):
                p_in = (cx + (rad - 10) * math.cos(edge_angle), cy - (rad - 10) * math.sin(edge_angle))
                p_out = (cx + (rad + 10) * math.cos(edge_angle), cy - (rad + 10) * math.sin(edge_angle))
                pygame.draw.line(surface, _POCKET_COLOR, p_in, p_out, 2)
            assert self._font_tiny is not None
            label = self._font_tiny.render("KO", True, _POCKET_COLOR)
            lx = int(cx + (rad + 20) * math.cos(angle)) - label.get_width() // 2
            ly = int(cy - (rad + 20) * math.sin(angle)) - label.get_height() // 2
            surface.blit(label, (lx, ly))

        # Solid rim wall arcs.
        shadow_rect = pygame.Rect(cx - rad - 4, cy - rad - 4, (rad + 4) * 2, (rad + 4) * 2)
        wall_rect = pygame.Rect(cx - rad - 2, cy - rad - 2, (rad + 2) * 2, (rad + 2) * 2)
        for start_a, stop_a in self._solid_arcs:
            pygame.draw.arc(surface, _WALL_SHADOW, shadow_rect, start_a, stop_a, width=8)
            pygame.draw.arc(surface, _WALL_COLOR, wall_rect, start_a, stop_a, width=4)

    def _draw_trails(self, surface: pygame.Surface) -> None:
        for i in range(2):
            pts = self._trails[i]
            if len(pts) < 2:
                continue
            base_color = _PLAYER_COLORS[i]
            n = len(pts) - 1
            for k in range(n):
                t = (k + 1) / n
                color = (
                    int(_ARENA_MID[0] + (base_color[0] - _ARENA_MID[0]) * t * 0.75),
                    int(_ARENA_MID[1] + (base_color[1] - _ARENA_MID[1]) * t * 0.75),
                    int(_ARENA_MID[2] + (base_color[2] - _ARENA_MID[2]) * t * 0.75),
                )
                p0 = self.world_to_screen(pts[k])
                p1 = self.world_to_screen(pts[k + 1])
                pygame.draw.line(surface, color, p0, p1, max(1, int(4 * t)))

    def _draw_tops(self, surface: pygame.Surface, state: MatchState) -> None:
        top_r = max(8, int(round(self.config.beyblade.radius * self._scale)))
        assert self._font_tiny is not None

        for i in range(2):
            top = state.tops[i]
            sx, sy = self.world_to_screen(top.pos)
            color = _PLAYER_COLORS[i]
            dark = _PLAYER_DARK[i]

            if top.ring_out:
                pygame.draw.circle(surface, _POCKET_COLOR, (sx, sy), top_r, width=2)
                continue

            # Impact flash ring.
            if self._flash_timers[i] > 0:
                flash_r = top_r + 6 + (6 - self._flash_timers[i]) * 2
                pygame.draw.circle(surface, (255, 245, 200), (sx, sy), flash_r, width=2)

            # Outer spin arc around top during battle.
            if state.phase == 1:
                spin_frac = max(0.0, min(1.0, top.spin / self.config.beyblade.max_spin))
                ring_rect = pygame.Rect(sx - top_r - 5, sy - top_r - 5, (top_r + 5) * 2, (top_r + 5) * 2)
                pygame.draw.arc(
                    surface,
                    color,
                    ring_rect,
                    math.pi * 0.5,
                    math.pi * 0.5 + spin_frac * 2.0 * math.pi,
                    width=2,
                )

            # Body disc.
            pygame.draw.circle(surface, dark, (sx, sy), top_r)
            pygame.draw.circle(surface, color, (sx, sy), top_r, width=3)

            # Rotating spokes indicating spin motion.
            angle = self._rotor_angles[i]
            for k in range(3):
                sa = angle + k * (2.0 * math.pi / 3.0)
                x1 = sx + int(round((top_r - 3) * math.cos(sa)))
                y1 = sy - int(round((top_r - 3) * math.sin(sa)))
                pygame.draw.line(surface, color, (sx, sy), (x1, y1), 2)

            # Center hub + label.
            hub_r = max(4, top_r // 3)
            pygame.draw.circle(surface, _TEXT_PRIMARY, (sx, sy), hub_r)
            label = self._font_tiny.render(_PLAYER_NAMES[i], True, _TEXT_PRIMARY)
            surface.blit(label, (sx - label.get_width() // 2, sy - top_r - 21))

    def _draw_arrow(
        self,
        surface: pygame.Surface,
        start: tuple[int, int],
        vec_px: tuple[float, float],
        color: tuple[int, int, int],
        width: int = 2,
    ) -> None:
        dx, dy = vec_px
        length = math.hypot(dx, dy)
        if length < 5.0:
            return
        max_len = 86.0
        if length > max_len:
            scale = max_len / length
            dx *= scale
            dy *= scale
            length = max_len

        end = (int(round(start[0] + dx)), int(round(start[1] + dy)))
        pygame.draw.line(surface, color, start, end, width)

        ux, uy = dx / length, dy / length
        head_len = min(10.0, max(6.0, length * 0.28))
        head_w = head_len * 0.55
        left = (
            end[0] - ux * head_len - uy * head_w,
            end[1] - uy * head_len + ux * head_w,
        )
        right = (
            end[0] - ux * head_len + uy * head_w,
            end[1] - uy * head_len - ux * head_w,
        )
        pygame.draw.polygon(surface, color, [end, left, right])

    def _draw_vectors(self, surface: pygame.Surface, state: MatchState) -> None:
        vel_scale = self._scale * 0.14
        steer_scale = self._scale * 0.13
        bowl_scale = self._scale * 0.08
        for i in range(2):
            top = state.tops[i]
            if top.ring_out:
                continue
            origin = self.world_to_screen(top.pos)
            # Flip y for screen coordinates.
            self._draw_arrow(
                surface,
                origin,
                (float(top.bowl_force[0]) * bowl_scale, -float(top.bowl_force[1]) * bowl_scale),
                _VEC_BOWL_COLOR,
                width=2,
            )
            self._draw_arrow(
                surface,
                origin,
                (float(top.steer_force[0]) * steer_scale, -float(top.steer_force[1]) * steer_scale),
                _VEC_STEER_COLOR,
                width=2,
            )
            self._draw_arrow(
                surface,
                origin,
                (float(top.vel[0]) * vel_scale, -float(top.vel[1]) * vel_scale),
                _VEC_VEL_COLOR,
                width=2,
            )

    def _draw_vector_legend(self, surface: pygame.Surface) -> None:
        assert self._font_tiny is not None
        x, y = 18, 16
        items = (
            ("VEL", _VEC_VEL_COLOR),
            ("STEER", _VEC_STEER_COLOR),
            ("BOWL", _VEC_BOWL_COLOR),
        )
        for label_text, color in items:
            pygame.draw.line(surface, color, (x, y + 6), (x + 16, y + 6), 3)
            txt = self._font_tiny.render(label_text, True, _TEXT_SECONDARY)
            surface.blit(txt, (x + 22, y))
            x += 78

    def _draw_sidebar(
        self,
        surface: pygame.Surface,
        state: MatchState,
        hud_info: dict[str, str] | None,
    ) -> None:
        assert self._font_title is not None
        assert self._font_med is not None
        assert self._font_small is not None
        assert self._font_tiny is not None

        sx = self._sidebar_x
        pygame.draw.rect(surface, _SIDEBAR_BG, (sx, 0, _SIDEBAR_WIDTH, self.height))
        pygame.draw.line(surface, _SIDEBAR_BORDER, (sx, 0), (sx, self.height), 2)

        pad = 20
        x = sx + pad
        inner_w = _SIDEBAR_WIDTH - 2 * pad
        y = 18

        # Title + Phase pill.
        title_surf = self._font_title.render("BEYBLADE RL", True, _TEXT_PRIMARY)
        surface.blit(title_surf, (x, y))
        y += 32

        if state.done:
            phase_text, phase_color = "MATCH OVER", (245, 198, 72)
        elif state.phase == 0:
            phase_text, phase_color = "PHASE 0: LAUNCH", (255, 196, 68)
        else:
            phase_text, phase_color = "PHASE 1: BATTLE", (82, 222, 146)

        pill_rect = pygame.Rect(x, y, inner_w, 28)
        pygame.draw.rect(surface, (30, 38, 56), pill_rect, border_radius=6)
        pygame.draw.rect(surface, phase_color, pill_rect, width=1, border_radius=6)
        p_surf = self._font_small.render(phase_text, True, phase_color)
        surface.blit(p_surf, (x + (inner_w - p_surf.get_width()) // 2, y + 6))
        y += 38

        # Battle timer & optional HUD info.
        timer_val = state.launch_elapsed if state.phase == 0 else state.battle_elapsed
        timer_lbl = "LAUNCH CLOCK" if state.phase == 0 else "BATTLE TIME"
        t_surf = self._font_small.render(f"{timer_lbl}: {timer_val:5.2f}s", True, _TEXT_SECONDARY)
        surface.blit(t_surf, (x, y))
        y += 22

        if hud_info:
            for key, value in hud_info.items():
                line = self._font_tiny.render(f"{key}: {value}", True, _TEXT_MUTED)
                surface.blit(line, (x, y))
                y += 16
            y += 6
        else:
            y += 8

        # Spin bars for P1 and P2.
        max_spin = self.config.beyblade.max_spin
        for i in range(2):
            top = state.tops[i]
            color = _PLAYER_COLORS[i]

            header = self._font_med.render(f"PLAYER {i + 1}", True, color)
            surface.blit(header, (x, y))

            # Status / Launch zone badge on right.
            if top.ring_out:
                badge_text, badge_color = "RING-OUT", _POCKET_COLOR
            elif state.phase == 1 and top.spin <= 0.0:
                badge_text, badge_color = "SPIN-OUT", _POCKET_COLOR
            elif top.launch_timed_out:
                badge_text, badge_color = "TIMEOUT", _ZONE_COLORS["red"]
            elif top.launch_zone is not None:
                badge_text = top.launch_zone.upper()
                badge_color = _ZONE_COLORS[top.launch_zone]
            else:
                badge_text, badge_color = "AIMING", _TEXT_MUTED

            b_surf = self._font_tiny.render(badge_text, True, badge_color)
            surface.blit(b_surf, (x + inner_w - b_surf.get_width(), y + 2))
            y += 22

            bar_rect = pygame.Rect(x, y, inner_w, 18)
            pygame.draw.rect(surface, (34, 42, 60), bar_rect, border_radius=4)
            frac = max(0.0, min(1.0, top.spin / max_spin))
            if frac > 0.0:
                fill_w = max(2, int(round(inner_w * frac)))
                pygame.draw.rect(surface, color, pygame.Rect(x, y, fill_w, 18), border_radius=4)
            pygame.draw.rect(surface, _SIDEBAR_BORDER, bar_rect, width=1, border_radius=4)

            spin_txt = self._font_tiny.render(
                f"{top.spin:5.1f} / {max_spin:.0f}", True, _TEXT_PRIMARY
            )
            surface.blit(spin_txt, (x + (inner_w - spin_txt.get_width()) // 2, y + 3))
            y += 32

        # Divider.
        y += 4
        pygame.draw.line(surface, _SIDEBAR_BORDER, (x, y), (x + inner_w, y), 1)
        y += 16

        # Launch timing meter.
        lz_title = self._font_med.render("LAUNCH METER", True, _TEXT_PRIMARY)
        surface.blit(lz_title, (x, y))
        y += 24

        lz = self.config.launch_zones
        meter_h = 26
        meter_rect = pygame.Rect(x, y, inner_w, meter_h)
        cx_m = x + inner_w / 2.0
        half_w = inner_w / 2.0

        # Background red fill, overlaid with yellow then green center bands.
        pygame.draw.rect(surface, _ZONE_COLORS["red"], meter_rect, border_radius=4)
        yel_half = int(round(half_w * lz.yellow_max))
        pygame.draw.rect(
            surface,
            _ZONE_COLORS["yellow"],
            pygame.Rect(int(round(cx_m - yel_half)), y, yel_half * 2, meter_h),
        )
        grn_half = int(round(half_w * lz.green_max))
        pygame.draw.rect(
            surface,
            _ZONE_COLORS["green"],
            pygame.Rect(int(round(cx_m - grn_half)), y, grn_half * 2, meter_h),
        )
        pygame.draw.rect(surface, _TEXT_PRIMARY, meter_rect, width=1, border_radius=4)
        # Center tick.
        pygame.draw.line(surface, (18, 22, 32), (int(round(cx_m)), y), (int(round(cx_m)), y + meter_h), 1)

        # P1 cursor (prominent needle) and P2 cursor (small triangle).
        c0 = max(-1.0, min(1.0, state.tops[0].launch_cursor))
        c0_x = int(round(cx_m + c0 * half_w))
        pygame.draw.line(surface, (255, 255, 255), (c0_x, y - 5), (c0_x, y + meter_h + 5), 3)
        pygame.draw.circle(surface, _PLAYER_COLORS[0], (c0_x, y - 6), 4)

        c1 = max(-1.0, min(1.0, state.tops[1].launch_cursor))
        c1_x = int(round(cx_m + c1 * half_w))
        pygame.draw.polygon(
            surface,
            _PLAYER_COLORS[1],
            [(c1_x, y + meter_h + 2), (c1_x - 5, y + meter_h + 10), (c1_x + 5, y + meter_h + 10)],
        )
        y += meter_h + 18

        # Timeout countdown bar.
        rem_frac = max(0.0, min(1.0, 1.0 - state.launch_elapsed / lz.timeout_seconds))
        t_bar_h = 6
        pygame.draw.rect(surface, (34, 42, 60), pygame.Rect(x, y, inner_w, t_bar_h), border_radius=3)
        if rem_frac > 0.0:
            t_color = _ZONE_COLORS["green"] if rem_frac > 0.4 else _ZONE_COLORS["red"]
            pygame.draw.rect(
                surface,
                t_color,
                pygame.Rect(x, y, int(round(inner_w * rem_frac)), t_bar_h),
                border_radius=3,
            )
        y += 12
        if state.phase == 0:
            aiming = self._human_player and not state.tops[0].launched
            hint = "Press SPACE in GREEN zone!" if aiming else "Waiting for launch..."
        else:
            hint = "Steer with WASD / Arrows" if self._human_player else ""
        h_surf = self._font_tiny.render(hint, True, _TEXT_SECONDARY)
        surface.blit(h_surf, (x, y))
        y += 26

        # Controls cheat-sheet pinned near bottom.
        controls_y = self.height - 138
        pygame.draw.line(surface, _SIDEBAR_BORDER, (x, controls_y - 10), (x + inner_w, controls_y - 10), 1)
        c_title = self._font_small.render("CONTROLS", True, _TEXT_PRIMARY)
        surface.blit(c_title, (x, controls_y))
        cy = controls_y + 22
        for line_text in self._controls:
            l_surf = self._font_tiny.render(line_text, True, _TEXT_MUTED)
            surface.blit(l_surf, (x, cy))
            cy += 17

    def _draw_match_over_overlay(self, surface: pygame.Surface, state: MatchState) -> None:
        assert self._font_large is not None
        assert self._font_med is not None
        assert self._font_small is not None

        box_w, box_h = 360, 168
        box_x = self._arena_cx - box_w // 2
        box_y = self._arena_cy - box_h // 2

        overlay = pygame.Surface((box_w, box_h), pygame.SRCALPHA)
        overlay.fill((12, 16, 26, 220))
        surface.blit(overlay, (box_x, box_y))

        if state.winner == 0:
            headline, accent = "PLAYER 1 WINS", _PLAYER_COLORS[0]
        elif state.winner == 1:
            headline, accent = "PLAYER 2 WINS", _PLAYER_COLORS[1]
        else:
            headline, accent = "DRAW", (244, 196, 58)

        pygame.draw.rect(surface, accent, (box_x, box_y, box_w, box_h), width=2, border_radius=10)

        h_surf = self._font_large.render(headline, True, accent)
        surface.blit(h_surf, (box_x + (box_w - h_surf.get_width()) // 2, box_y + 26))

        reason_surf = self._font_med.render(
            f"{_reason_label(state.termination_reason)}  •  {state.battle_elapsed:.2f}s",
            True,
            _TEXT_PRIMARY,
        )
        surface.blit(reason_surf, (box_x + (box_w - reason_surf.get_width()) // 2, box_y + 78))

        prompt = self._font_small.render(
            "SPACE: Next Match   R: Replay   ESC: Quit",
            True,
            _TEXT_SECONDARY,
        )
        surface.blit(prompt, (box_x + (box_w - prompt.get_width()) // 2, box_y + 122))

    def close(self) -> None:
        """Close the pygame display window if open (idempotent)."""
        if self._display_initialized:
            pygame.display.quit()
            self._screen = None
            self._display_initialized = False
