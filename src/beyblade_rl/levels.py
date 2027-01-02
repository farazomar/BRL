"""Difficulty levels for playing against the computer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from beyblade_rl.opponents import ChaserBot, OpponentPolicy
from beyblade_rl.self_play import SnapshotBot

_AGENT_DIR = Path(__file__).parent / "agents"
# Agents not trained in every stadium only know these; elsewhere they play out of their depth.
AGENT_STADIUMS = frozenset({"classic"})


@dataclass(frozen=True)
class Level:
    """A selectable opponent; `agent` names a bundled snapshot, or None for a scripted bot."""

    key: str
    label: str
    description: str
    agent: str | None = None
    all_stadiums: bool = False  # Whether the agent trained in every stadium

    def make(self) -> OpponentPolicy:
        if self.agent is None:
            return ChaserBot()
        return SnapshotBot(_AGENT_DIR / self.agent)

    def is_trained_for(self, stadium_key: str) -> bool:
        return self.agent is None or self.all_stadiums or stadium_key in AGENT_STADIUMS


LEVELS: dict[str, Level] = {
    level.key: level
    for level in (
        Level("easy", "Easy", "Scripted bot"),
        Level("medium", "Medium", "Phase 4 agent", "medium.npz"),
        Level("hard", "Hard", "Self-play agent", "hard_varied.npz", all_stadiums=True),
    )
}
