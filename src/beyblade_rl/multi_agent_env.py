"""PettingZoo two-player ParallelEnv around the Beyblade physics engine for self-play."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from gymnasium import spaces
from gymnasium.utils import seeding
from pettingzoo import ParallelEnv

from beyblade_rl.config import SimConfig
from beyblade_rl.env import AgentIndex, build_observation, compute_reward, make_observation_space
from beyblade_rl.physics import BeybladePhysics, MatchState, StepEvents

if TYPE_CHECKING:
    from beyblade_rl.renderer import BeybladeRenderer

AGENTS = ("player_0", "player_1")

# x/y components of build_observation: self pos & vel, opponent pos & vel,
# relative pos & vel, and nearest-pocket offset.
_XY_OBS = np.array([6, 7, 8, 9, 13, 14, 15, 16, 19, 20, 21, 22, 24, 25])


def to_player_view(obs: np.ndarray, agent_idx: AgentIndex) -> np.ndarray:
    """Rotate Player 2's observation by 180 degrees so both players see Player 1's side."""
    view = obs.copy()
    if agent_idx == 1:
        view[_XY_OBS] *= -1.0
    return view


def to_world_action(action: np.ndarray, agent_idx: AgentIndex) -> np.ndarray:
    """Convert an action from the player's view to world coordinates."""
    world = action.copy()
    if agent_idx == 1:
        world[:2] *= -1.0
    return world


class BeybladeParallelEnv(ParallelEnv[str, np.ndarray, np.ndarray]):
    """Symmetric two-player match; both agents act simultaneously each step.

    Observations and actions use each player's own view, so one policy can play
    either side. The default stadium is symmetric under this rotation; a custom one
    with one-sided pockets or spawns gives the two players different situations.
    """

    metadata: dict[str, Any] = {
        "name": "beyblade_v0",
        "render_modes": ["human", "rgb_array"],
        "render_fps": 60,
        "is_parallelizable": True,
    }

    def __init__(self, config: SimConfig | None = None, render_mode: str | None = None) -> None:
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Unsupported render_mode {render_mode!r}; expected None or one of "
                f"{self.metadata['render_modes']}"
            )
        self.config: SimConfig = config if config is not None else SimConfig()
        self.render_mode = render_mode
        self.possible_agents: list[str] = list(AGENTS)
        self.agents: list[str] = []
        self.observation_spaces = {a: make_observation_space() for a in AGENTS}
        self.action_spaces = {
            a: spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32) for a in AGENTS
        }

        self._np_random, _ = seeding.np_random()
        self._sim = BeybladePhysics(self.config)
        self._state: MatchState = self._sim.get_state()
        self._events: StepEvents | None = None
        self._renderer: BeybladeRenderer | None = None

    def observation_space(self, agent: str) -> spaces.Box:
        return self.observation_spaces[agent]

    def action_space(self, agent: str) -> spaces.Box:
        return self.action_spaces[agent]

    def _observations(self) -> dict[str, np.ndarray]:
        return {
            a: to_player_view(build_observation(self._state, i, self.config), i)
            for i, a in enumerate(AGENTS)
        }

    def _infos(self) -> dict[str, dict[str, Any]]:
        state = self._state
        return {
            a: {
                "phase": state.phase,
                "battle_elapsed": state.battle_elapsed,
                "spin": state.tops[i].spin,
                "opp_spin": state.tops[1 - i].spin,
                "launch_zone": state.tops[i].launch_zone,
                "termination_reason": state.termination_reason,
                "is_win": state.done and state.winner == i,
                "is_loss": state.done and state.winner == 1 - i,
                "is_draw": state.done and state.winner is None,
            }
            for i, a in enumerate(AGENTS)
        }

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
        del options
        if seed is not None:
            self._np_random, _ = seeding.np_random(seed)
        self.agents = list(AGENTS)
        self._state = self._sim.reset(seed=int(self._np_random.integers(0, 2**31 - 1)))
        self._events = None
        if self._renderer is not None:
            self._renderer.reset_visuals()
        if self.render_mode == "human":
            self.render()
        return self._observations(), self._infos()

    def step(
        self,
        actions: dict[str, np.ndarray],
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict[str, Any]],
    ]:
        if set(actions) != set(self.agents):
            raise ValueError(
                f"actions must cover exactly the live agents {self.agents}, got {sorted(actions)}"
            )
        if not self.agents:
            return {}, {}, {}, {}, {}

        world: list[np.ndarray] = []
        for i, agent in enumerate(AGENTS):
            act = np.asarray(actions[agent], dtype=np.float64)
            if act.shape != (3,) or not np.all(np.isfinite(act)):
                raise ValueError(f"{agent} action must be 3 finite values, got {act}")
            world.append(to_world_action(np.clip(act, -1.0, 1.0), i))

        self._state, self._events = self._sim.step(world[0], world[1])
        state, events = self._state, self._events

        rewards = {a: compute_reward(state, events, i, self.config) for i, a in enumerate(AGENTS)}
        terminations = {a: state.terminated for a in AGENTS}
        truncations = {a: state.truncated for a in AGENTS}
        if state.done:
            self.agents = []
        if self.render_mode == "human":
            self.render()
        return self._observations(), rewards, terminations, truncations, self._infos()

    def render(self) -> np.ndarray | None:
        if self.render_mode is None:
            return None
        if self._renderer is None:
            from beyblade_rl.renderer import BeybladeRenderer

            self._renderer = BeybladeRenderer(self.config)
        return self._renderer.render(self._state, events=self._events, mode=self.render_mode)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
