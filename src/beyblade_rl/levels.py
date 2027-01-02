"""Difficulty levels for playing against the computer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from beyblade_rl.opponents import ChaserBot, OpponentPolicy
from beyblade_rl.self_play import SnapshotBot

_AGENT_DIR = Path(__file__).parent / "agents"
# Each level's main agent has only trained here; elsewhere it plays, but out of its depth.
AGENT_STADIUMS = frozenset({"classic"})
# Trained in every stadium with every build, and used where it is the harder one to beat.
_VARIED_AGENT = "hard_varied.npz"


@dataclass(frozen=True)
class Level:
    """A selectable opponent; `agent` names a bundled snapshot, or None for a scripted bot."""

    key: str
    label: str
    description: str
    agent: str | None = None
    varied_stadiums: frozenset[str] = frozenset()  # Where _VARIED_AGENT plays instead

    def make(self, stadium_key: str = "classic") -> OpponentPolicy:
        if self.agent is None:
            return ChaserBot()
        name = _VARIED_AGENT if stadium_key in self.varied_stadiums else self.agent
        return SnapshotBot(_AGENT_DIR / name)

    def is_trained_for(self, stadium_key: str) -> bool:
        return self.agent is None or stadium_key in AGENT_STADIUMS | self.varied_stadiums


LEVELS: dict[str, Level] = {
    level.key: level
    for level in (
        Level("easy", "Easy", "Scripted bot"),
        Level("medium", "Medium", "Phase 4 agent", "medium.npz"),
        Level(
            "hard",
            "Hard",
            "Self-play agent",
            "hard.npz",
            frozenset({"four_gates", "fortress", "flat_ring"}),
        ),
    )
}
