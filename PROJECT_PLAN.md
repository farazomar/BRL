# Beyblade RL (`BRL`) — Project Spec & Phased Plan

## Goal
Build a reinforcement learning project where identical Beyblades learn to time launches and steer partially inside a concave stadium using PPO and self-play.

## Core Environment Rules
1. **Equal builds:** Every Beyblade spends the same 15 points on ATK, DEF, and STA. A 5/5/5 build uses the shared mass, drag, launch speed, and decay values unchanged. (Revised 2026-12-27 from "identical tops"; see [plan 001](docs/001-beyblade-types-stadiums-human-vs-ai.md).)
2. **Launch-timing phase (`phase = 0`):** An oscillating cursor moves across Red / Yellow / Green zones in `[-1, 1]` with a hard timeout that forces a weak Red launch if expired.
   - Green (`|cursor| 0.00–0.22`): spin ratio `0.90–1.00`, `100%` launch speed, minimal angle jitter.
   - Yellow (`0.22–0.58`): spin ratio `0.65–0.89`, `75–85%` launch speed, slight jitter.
   - Red (`0.58–1.00`): spin ratio `0.35–0.64`, `50–65%` launch speed, larger jitter.
3. **Battle phase (`phase = 1`):**
   - Direction is driven by the concave stadium bowl restoring force toward `(0, 0)` plus bounded AI steering force (`magnitude <= 1.0`, normalized so diagonals get no extra thrust). Aligned steering speeds the top up; perpendicular steering bends its trajectory smoothly.
   - Spin velocity is **read-only after launch** (no action controls spin in Battle). Spin decays continuously over time and drops on obstacle/wall and Beyblade-vs-Beyblade collisions (giving a slight attacker advantage to the faster incoming top so head-on hits don't stall into draws).
   - Win conditions: Spin-Out (`spin <= 0`) or Ring-Out (crossing arena rim / knockout pocket).

## Technical Constraints & Stack
- OS: macOS (Apple Silicon / CPU PPO training).
- Python: 3.12 or 3.13 inside `.venv` (`pygame-ce` and `pettingzoo` require 3.11+).
- Packages: `gymnasium==1.4.0`, `stable-baselines3[extra]==2.9.2` (includes `pygame-ce`, `tensorboard`, `opencv-python`, `pandas`, `matplotlib`), `numpy`, `pytest`. Phase 5 adds `pettingzoo==1.28.0`. Optional Phase 6 adds `mujoco==4.2.0`.
- Architecture: Decouple pure NumPy physics (`physics.py`) from Gymnasium/PyTorch. Use a flat `Box(-1.0, 1.0, shape=(3,))` action space `[ax, ay, launch_trigger]` because SB3 PPO does not natively support `Dict`/`Tuple` action spaces. Use frozen `@dataclass` configs.
- Anti-exploit rewards: Terminal `+10` win / `-10` loss / `-2` draw plus small shaped spin-drain delta (`opp_spin_loss - self_spin_loss`). Avoid per-step survival bonuses. Return freshly copied arrays from `reset()` and `step()`.

## Target Repo Layout (`src/` layout)
- `pyproject.toml`
- `src/beyblade_rl/config.py` (frozen dataclasses: Stadium, Beyblade, LaunchZones, Rewards)
- `src/beyblade_rl/physics.py` (deterministic 2D engine, `dt = 1/120` s substeps, 2-phase state machine)
- `src/beyblade_rl/renderer.py` (`pygame-ce` visualization: bowl contours, meter, spin bars, velocity + force arrows)
- `src/beyblade_rl/opponents.py` (StationaryBot, ChaserBot, RimAvoiderBot)
- `src/beyblade_rl/env.py` (Gymnasium Env)
- `src/beyblade_rl/multi_agent_env.py` (PettingZoo `ParallelEnv` for symmetric self-play)
- `scripts/`: `play_human.py`, `train_ppo.py`, `watch_agent.py`, `eval_tournament.py`
- `tests/`: `test_physics.py`, `test_env.py`

## Phased Build Plan & Exit Gates
- **Phase 0 (Repo & Config):** Configure `pyproject.toml` (`src/` layout), install editable package, write `config.py`. *Gate:* editable install and `pytest` run cleanly.
- **Phase 1 (Pure 2D Physics):** Implement `physics.py` and `tests/test_physics.py` asserting spin never increases after launch, Green outperforms Yellow/Red, steering accelerates/curves properly, and no `NaN`s occur. *Gate:* all invariant tests pass.
- **Phase 2 (Manual Playtest):** Build `renderer.py` and `scripts/play_human.py` (`Space` to launch, `WASD`/Arrows to steer). Play 15–20 matches to tune feel (~8–15s matches). *Gate:* intuitive curves and decisive Spin-Out / Ring-Out endings.
- **Phase 3 (Gymnasium Wrapper):** Add scripted bots in `opponents.py` and `env.py`. Pass `gymnasium.utils.env_checker.check_env(env)` and benchmark headless FPS. *Gate:* zero checker errors.
- **Phase 4 (PPO Curriculum):** Train SB3 `PPO("MlpPolicy")` on CPU with 4–8 `SubprocVecEnv` workers, `VecMonitor`, `EvalCallback`, `CheckpointCallback`, and TensorBoard across Stage A (Stationary), Stage B (Chaser), and Stage C (RimAvoider + cursor speed/start randomization). *Gate:* ~75%+ win rate vs. RimAvoiderBot over 100 eval episodes and visual inspection in `watch_agent.py`.
- **Phase 5 (Self-Play):** Wrap `physics.py` in PettingZoo `ParallelEnv`, pass `parallel_api_test`, train with a frozen snapshot pool (mix of recent, older, and scripted bots), and rank generations via Elo in `eval_tournament.py`. *Gate:* the chosen agent clearly beats the starting agent and all three bots on held-out matches. (Revised 2026-12-27: the original gate, newer checkpoints consistently beating older ones, was not met; progress levels off after about 5 generations.)
- **Phase 6 (Optional Polish / 3D):** Human vs. AI mode, arena presets, GIF highlights, CI check, or optional swap of `physics.py` backend to `mujoco==4.2.0`.

## Working Rule for Agent
Work **one phase at a time**. Stop after each phase's exit gate, show test/verification results, and wait for approval before starting the next phase.
