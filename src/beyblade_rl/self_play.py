"""Frozen-snapshot opponents and head-to-head matches for self-play."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from beyblade_rl.builds import NEUTRAL_BUILD, Build
from beyblade_rl.config import SimConfig
from beyblade_rl.env import AgentIndex, build_observation
from beyblade_rl.multi_agent_env import to_player_view, to_world_action
from beyblade_rl.opponents import SCRIPTED_OPPONENTS, OpponentPolicy, make_opponent
from beyblade_rl.physics import BeybladePhysics, MatchState

if TYPE_CHECKING:
    from stable_baselines3 import PPO

SNAPSHOT_GLOB = "gen_*.npz"


def save_snapshot(model: PPO, path: str | Path) -> None:
    """Export a Tanh-MLP PPO actor's weights to .npz, visible to workers only once complete."""
    from torch import nn

    layers = [*model.policy.mlp_extractor.policy_net, model.policy.action_net]
    if any(not isinstance(m, (nn.Linear, nn.Tanh)) for m in layers):
        raise ValueError("save_snapshot supports only Linear/Tanh actor networks")
    arrays: dict[str, np.ndarray] = {}
    for i, layer in enumerate(m for m in layers if isinstance(m, nn.Linear)):
        arrays[f"w{i}"] = layer.weight.detach().cpu().numpy()
        arrays[f"b{i}"] = layer.bias.detach().cpu().numpy()
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


class SnapshotBot:
    """Plays a frozen PPO actor deterministically with NumPy only, from either side."""

    def __init__(self, path: str | Path) -> None:
        with np.load(path) as data:
            self._layers = [(data[f"w{i}"], data[f"b{i}"]) for i in range(len(data.files) // 2)]

    def reset(self, rng: np.random.Generator | None = None) -> None:
        del rng

    def act(self, state: MatchState, agent_idx: AgentIndex, config: SimConfig) -> np.ndarray:
        x = to_player_view(build_observation(state, agent_idx, config), agent_idx)
        for w, b in self._layers[:-1]:
            x = np.tanh(w @ x + b)
        w, b = self._layers[-1]
        action = np.clip(w @ x + b, -1.0, 1.0).astype(np.float64)
        return to_world_action(action, agent_idx)


class PoolBot:
    """Draws a new opponent each episode: a scripted bot, the newest snapshot, or an older one."""

    def __init__(
        self,
        pool_dir: str | Path,
        scripted_prob: float = 0.3,
        latest_prob: float = 0.35,
    ) -> None:
        if min(scripted_prob, latest_prob) < 0.0 or scripted_prob + latest_prob > 1.0:
            raise ValueError("scripted_prob and latest_prob must be >= 0 and sum to at most 1")
        self.pool_dir = Path(pool_dir)
        self.scripted_prob = scripted_prob
        self.latest_prob = latest_prob
        self._scripted = [make_opponent(name) for name in SCRIPTED_OPPONENTS]
        self._cache: dict[str, SnapshotBot] = {}
        self._active: OpponentPolicy = self._scripted[0]

    def reset(self, rng: np.random.Generator | None = None) -> None:
        rng = rng if rng is not None else np.random.default_rng()
        # Re-list every episode so running workers pick up new generations.
        paths = sorted(self.pool_dir.glob(SNAPSHOT_GLOB))
        if not paths:
            raise FileNotFoundError(f"No {SNAPSHOT_GLOB} snapshots in {self.pool_dir}")
        roll = float(rng.random())
        if roll < self.scripted_prob:
            self._active = self._scripted[int(rng.integers(len(self._scripted)))]
        else:
            if roll < self.scripted_prob + self.latest_prob or len(paths) == 1:
                path = paths[-1]
            else:
                path = paths[int(rng.integers(len(paths) - 1))]
            if path.name not in self._cache:
                self._cache[path.name] = SnapshotBot(path)
            self._active = self._cache[path.name]
        self._active.reset(rng)

    def act(self, state: MatchState, agent_idx: AgentIndex, config: SimConfig) -> np.ndarray:
        return self._active.act(state, agent_idx, config)


@dataclass(frozen=True)
class MatchupResult:
    """Outcome counts from the first policy's perspective."""

    wins: int
    losses: int
    draws: int
    green_launches: int

    @property
    def matches(self) -> int:
        return self.wins + self.losses + self.draws

    @property
    def win_rate(self) -> float:
        return self.wins / self.matches


def play_matchup(
    policy: OpponentPolicy,
    opponent: OpponentPolicy,
    config: SimConfig,
    n_matches: int,
    seed: int,
    builds: tuple[Build, Build] = (NEUTRAL_BUILD, NEUTRAL_BUILD),
) -> MatchupResult:
    """Play seeded matches, alternating which side `policy` starts on.

    `builds` holds the build of `policy`, then of `opponent`.
    """
    if n_matches < 1:
        raise ValueError(f"n_matches must be >= 1, got {n_matches}")
    sim = BeybladePhysics(config)
    wins = losses = draws = green = 0
    for k in range(n_matches):
        side: AgentIndex = 0 if k % 2 == 0 else 1
        pair = (policy, opponent) if side == 0 else (opponent, policy)
        state = sim.reset(seed=seed + k, builds=builds if side == 0 else builds[::-1])
        rng = np.random.default_rng(seed + k)
        for bot in pair:
            bot.reset(rng)
        while not state.done:
            state, _ = sim.step(pair[0].act(state, 0, config), pair[1].act(state, 1, config))
        wins += state.winner == side
        losses += state.winner == 1 - side
        draws += state.winner is None
        green += state.tops[side].launch_zone == "green"
    return MatchupResult(wins, losses, draws, green)
