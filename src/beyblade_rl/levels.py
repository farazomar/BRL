"""Difficulty levels for playing against the computer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from beyblade_rl.opponents import ChaserBot, OpponentPolicy
from beyblade_rl.self_play import SnapshotBot

_AGENT_DIR = Path(__file__).parent / "agents"
# Bundled agents have only trained here; elsewhere they play, but out of their depth.
AGENT_STADIUMS = frozenset({"classic"})


@dataclass(frozen=True)
class Level:
    """A selectable opponent; `agent` names a bundled snapshot, or None for a scripted bot."""

    key: str
    label: str
    description: str
    agent: str | None = None

    def make(self) -> OpponentPolicy:
        return ChaserBot() if self.agent is None else SnapshotBot(_AGENT_DIR / self.agent)

    def is_trained_for(self, stadium_key: str) -> bool:
        return self.agent is None or stadium_key in AGENT_STADIUMS


LEVELS: dict[str, Level] = {
    level.key: level
    for level in (
        Level("easy", "Easy", "Scripted bot"),
        Level("medium", "Medium", "Phase 4 agent", "medium.npz"),
        Level("hard", "Hard", "Self-play agent", "hard.npz"),
    )
}
