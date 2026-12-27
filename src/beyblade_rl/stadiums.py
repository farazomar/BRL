"""Named stadium presets for matches."""

from __future__ import annotations

import math
from dataclasses import dataclass

from beyblade_rl.config import Stadium

Color = tuple[int, int, int]


@dataclass(frozen=True)
class StadiumPreset:
    """A selectable stadium: its physics plus how it is shown."""

    key: str
    label: str
    description: str
    stadium: Stadium
    rim_color: Color  # Bowl shading at the outer lip
    center_color: Color  # Bowl shading at the centre


STADIUM_PRESETS: dict[str, StadiumPreset] = {
    preset.key: preset
    for preset in (
        StadiumPreset(
            "classic", "Classic", "The original arena", Stadium(), (28, 36, 54), (44, 56, 82)
        ),
        StadiumPreset(
            "four_gates",
            "Four Gates",
            "4 KO pockets",
            Stadium(
                knockout_pocket_angles=(0.0, math.pi / 2, math.pi, 3 * math.pi / 2),
                pocket_half_angle=math.radians(14.0),
            ),
            (44, 32, 54),
            (70, 50, 84),
        ),
        StadiumPreset(
            "fortress",
            "Fortress",
            "No KO, bouncy wall",
            Stadium(
                knockout_pocket_angles=(),
                pocket_half_angle=0.0,
                rim_over_speed=0.0,
                wall_restitution=0.8,
            ),
            (40, 42, 46),
            (66, 70, 78),
        ),
        StadiumPreset(
            "deep_bowl",
            "Deep Bowl",
            "Strong pull to centre",
            Stadium(bowl_stiffness=6.0),
            (14, 34, 48),
            (34, 84, 104),
        ),
        StadiumPreset(
            "flat_ring",
            "Flat Ring",
            "Weak pull, low rim",
            Stadium(bowl_stiffness=2.2, rim_over_speed=2.4),
            (50, 42, 32),
            (62, 53, 41),
        ),
    )
}
