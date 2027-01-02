# Beyblade RL (`BRL`)

A reinforcement learning project where identical Beyblades learn to time launches and steer inside a concave stadium using PPO and self-play.

See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the full specification, architecture notes, and phase exit gates.

## Core Environment Rules

1. **Equal builds:** Every Beyblade spends the same 15 points on ATK, DEF, and STA (`builds.py`), which scale the shared parameters in the frozen `Beyblade` dataclass. A 5/5/5 build uses them unchanged. The bundled Medium agent has only seen 5/5/5; agents trained with `--varied`, including Hard, see every build.
2. **Launch-timing phase (`phase = 0`):** An oscillating cursor moves across Red / Yellow / Green zones in `[-1, 1]`. A hard timeout forces a weak Red launch if expired (`spin_ratio = 0.35`, `speed_ratio = 0.50`).
3. **Battle phase (`phase = 1`):**
   - Motion is driven by the concave stadium bowl restoring force toward `(0, 0)` plus a bounded steering force (`magnitude <= 1.0`, normalized so diagonals gain no extra thrust). Aligned steering accelerates the top; perpendicular steering curves its trajectory smoothly.
   - Spin is **read-only after launch**—no action directly controls spin during battle. Spin decays continuously over time and drops on wall/obstacle and Beyblade-vs-Beyblade collisions, with a slight attacker advantage for the faster incoming top.
   - Win conditions: **Spin-Out** (`spin <= 0`) or **Ring-Out** (crossing the arena rim / knockout pocket).

### Launch Zones

| Zone | `abs(cursor)` | Spin Ratio | Launch Speed | Angle Jitter (rad) |
| --- | :---: | :---: | :---: | :---: |
| Green | `0.00–0.22` | `0.90–1.00` | `100%` | `0.03` |
| Yellow | `0.22–0.58` | `0.65–0.89` | `75–85%` | `0.12` |
| Red | `0.58–1.00` | `0.35–0.64` | `50–65%` | `0.30` |

### Action Space & Rewards

- **Action space:** Flat `Box(-1.0, 1.0, shape=(3,))` representing `[ax, ay, launch_trigger]` (compatible with SB3 PPO without `Dict`/`Tuple` spaces).
- **Anti-exploit rewards:** Terminal `+10` win / `-10` loss / `-2` draw plus a one-time launch-quality reward (`launch_spin_scale * spin_ratio`) and a small shaped spin-drain delta (`spin_drain_scale * (opp_spin_loss - self_spin_loss)`), with no per-step survival bonus.

## Tech Stack

- **OS:** macOS (Apple Silicon / CPU PPO training)
- **Python:** `>=3.12` managed with `uv` inside `.venv`
- **Installed dependencies (Phase 0):**
  - `gymnasium==1.4.0`
  - `stable-baselines3[extra]==2.9.2` (includes `pygame-ce`, `tensorboard`, `opencv-python`, `pandas`, `matplotlib`)
  - `numpy>=2.0`
  - `pytest>=9.0`
  - `pettingzoo==1.28.0` (Phase 5)
- **Planned later phases:**
  - Optional Phase 6: `mujoco==4.2.0`

## Setup & Usage

Install dependencies and the editable `beyblade-rl` package into `.venv`:

```bash
uv sync
```

Run the test suite:

```bash
.venv/bin/pytest -v
```

(Or with `uv`: `uv run pytest -v`.)

GitHub runs the same tests on every pull request and every push to `master` (`.github/workflows/tests.yml`).

### Play Against the AI

```bash
.venv/bin/python scripts/play_human.py
```

A setup screen lets you choose your Beyblade, a stadium, an opponent, and the opponent's Beyblade. To skip it, name any of them:

```bash
.venv/bin/python scripts/play_human.py --beyblade striker --stadium deep_bowl --opponent hard --rival bastion
```

- **Beyblades:** each spends 15 points on ATK, DEF, and STA. A stat of 8 or 9 sets its attack pattern.

  | Beyblade | ATK / DEF / STA | Pattern |
  | --- | :---: | --- |
  | `striker` | 8 / 4 / 3 | Rush: sweeps across the arena |
  | `bastion` | 3 / 8 / 4 | Anchor: settles in the centre |
  | `marathon` | 4 / 3 / 8 | Orbit: circles the bowl |
  | `vanguard` | 5 / 5 / 5 | Free: steering only |
  | Custom, such as `6/6/3` | 1–9 each, 15 in total | Set by a stat of 8 or 9 |

- **Stadiums:** `classic`, `four_gates`, `fortress`, `deep_bowl`, `flat_ring`.
- **Opponents:** `easy` (scripted bot), `medium` (Phase 4 agent), `hard` (self-play agent). `hard` was trained in every stadium with every Beyblade. `medium` was only trained in `classic` with 5/5/5 Beyblades; the game warns you when it may play oddly. The practice bots `idle`, `chaser`, and `orbit` are available from the command line.
- **Controls:** `Space` launch / next match, `WASD` or arrow keys to steer, `V` toggle arrows, `R` restart, `M` match setup, `Esc` quit and print a summary.

### Check Beyblade Balance (Phase 6)

Play every type against every other, with one agent steering both sides, or several that all play each other:

```bash
.venv/bin/python scripts/eval_balance.py --pilot hard --stadium classic
.venv/bin/python scripts/eval_balance.py --pilot hard path/to/agent.npz --matches 100
```

Balance is judged by the average over four strong agents, because a single agent mostly shows its own habits. In all five stadiums the types average 40–60% and every matchup is within 30–70%. Fortress is close to the limits (Striker 40%, Vanguard 59%), and a single agent on its own is usually not balanced. Before changing the values, also check that no simple bot can beat Hard easily with one of the types. [Plan 001](docs/001-beyblade-types-stadiums-human-vs-ai.md) has the full tables.

### Train PPO Curriculum (Phase 4)

Train `PPO("MlpPolicy")` on CPU in two stages, both with randomized launch cursor start & speed:

- **Stage L (`l`):** launch-only episodes that end when the agent launches, so PPO learns cursor timing.
- **Stage C (`c`):** full matches against `stationary`, `chaser`, and `rim_avoider`, drawn at random each episode.

Single-bot stages `a` (`stationary`) and `b` (`chaser`) remain available through `--stages`.

```bash
.venv/bin/python scripts/train_ppo.py \
  --n-envs 8 \
  --save-dir models/ppo_curriculum \
  --tb-log runs/ppo_curriculum \
  --stage-l-steps 300000 \
  --stage-c-steps 900000 \
  --final-eval-episodes 100
```

Monitor training curves in TensorBoard:

```bash
.venv/bin/tensorboard --logdir runs/ppo_curriculum
```

### Train for All Beyblades and Stadiums (Phase 6)

`--varied` draws a random stadium and two random builds every match, and shows both to the agent (observation version 2):

```bash
.venv/bin/python scripts/train_ppo.py --varied --n-envs 6 --seed 7 \
  --n-steps 2048 --batch-size 2048 --lr-c 3e-4 --stage-c-steps 5000000 \
  --save-dir models/varied_ppo --tb-log runs/varied_ppo
```

`train_self_play.py` also accepts `--varied`, starting from a `--varied` checkpoint. It saves each generation as an `.npz` snapshot. Check one against every scripted bot in every stadium (the target is 75% in each):

```bash
.venv/bin/python scripts/eval_agent.py models/self_play/gen_004.npz --matches 1000
```

The scripted `stationary` and `chaser` bots usually launch Yellow. To practise against good launches, add `green_stationary` or `green_chaser`, which wait for Green:

```bash
.venv/bin/python scripts/train_self_play.py --varied --init path/to/agent.zip \
  --save-dir models/green --rivals green_stationary rim_avoider --rival-prob 0.6 \
  --scripted-prob 0.3 --latest-prob 0.05 --lr 7e-5 --lr-final 2e-5
```

The game uses an agent trained this way for Hard (`src/beyblade_rl/agents/hard_varied.npz`). It wins at least 80% in every cell against the original bots and about 70–80% against `green_stationary`. The older Hard agent, `src/beyblade_rl/agents/hard.npz`, is kept for comparisons and balance checks. Hard beats it in Fortress and Flat Ring (84% and 64% wins), is ahead in Classic (49% to 42%), even in Deep Bowl (45% each), and behind in Four Gates (41% to 52%). It was still chosen everywhere because simple play beats it far less often: in Classic, Four Gates, and Deep Bowl, `rim_avoider` wins 3% of the time instead of 37–41%. `watch_agent.py` cannot show `--varied` agents yet.

### Train Self-Play (Phase 5)

Continue from a Phase 4 checkpoint against frozen past generations and the scripted bots:

```bash
.venv/bin/python scripts/train_self_play.py \
  --init models/ppo_launch/best_model.zip \
  --save-dir models/self_play \
  --generations 10 \
  --seed 7
```

Rank every generation and scripted bot in a round-robin Elo tournament:

```bash
.venv/bin/python scripts/eval_tournament.py models/self_play --matches 200
```

Watch or headlessly evaluate a saved checkpoint:

```bash
# Watch live in pygame-ce
.venv/bin/python scripts/watch_agent.py models/ppo_curriculum/best_model.zip \
  --opponent rim_avoider --randomize-cursor --episodes 5

# Headless 100-episode benchmark
.venv/bin/python scripts/watch_agent.py models/ppo_curriculum/best_model.zip \
  --opponent rim_avoider --randomize-cursor --episodes 100 --headless --seed 20000
```

### Training on Google Colab

`scripts/train_ppo.py` runs headlessly and accepts portable flags. On a free Colab runtime (typically 2 vCPUs), mount Google Drive for persistence and use `--n-envs 2 --device cpu`:

```bash
python scripts/train_ppo.py \
  --n-envs 2 \
  --device cpu \
  --save-dir /content/drive/MyDrive/brl/models/ppo_curriculum \
  --tb-log /content/drive/MyDrive/brl/runs/ppo_curriculum
```

You can download `best_model.zip` back to your machine and inspect it locally with `scripts/watch_agent.py`. *(Note: `src/beyblade_rl/sb3_utils.py` provides `load_ppo()` to work around a `torch==2.16.0` + `stable-baselines3==2.9.2` `ZipExtFile` checkpoint loading bug.)*

### Current Config Example

```python
from beyblade_rl import SimConfig

cfg = SimConfig()
launch = cfg.launch_zones.evaluate(0.10)  # green zone
print(launch)
print(cfg.dt, cfg.step_dt, cfg.max_launch_steps, cfg.max_battle_steps)
```

## Repository Layout

```text
BRL/
├── PROJECT_PLAN.md              # Source-of-truth spec and phased plan
├── README.md
├── pyproject.toml               # uv_build config (src/ layout, name: beyblade-rl)
├── uv.lock
├── src/beyblade_rl/
│   ├── __init__.py              # Package exports (Phase 0–1)
│   ├── config.py                # Frozen dataclasses: Stadium, Beyblade, LaunchZones, Rewards, SimConfig (Phase 0)
│   ├── builds.py                # ATK / DEF / STA builds, traits & attack patterns (Phase 6)
│   ├── physics.py               # Pure NumPy 2D engine, dt=1/120s (Phase 1)
│   ├── renderer.py              # pygame-ce visualization (Phase 2)
│   ├── stadiums.py              # Named stadium presets (Phase 6)
│   ├── levels.py                # Easy / Medium / Hard opponents (Phase 6)
│   ├── agents/                  # Bundled agent snapshots for Medium and Hard (Phase 6)
│   ├── setup_screen.py          # Pre-match Beyblade, stadium & opponent menu (Phase 6)
│   ├── opponents.py             # StationaryBot, ChaserBot, RimAvoiderBot (Phase 3)
│   ├── env.py                   # Gymnasium BeybladeEnv + spawn-safe EnvFactory (Phase 3–4)
│   ├── sb3_utils.py             # Cross-version SB3 PPO checkpoint loader (Phase 4)
│   ├── multi_agent_env.py       # PettingZoo ParallelEnv for self-play (Phase 5)
│   └── self_play.py             # Frozen-snapshot opponents, opponent pool & head-to-head matches (Phase 5)
├── scripts/
│   ├── play_human.py            # Human vs. AI game (Phase 2, 6)
│   ├── train_ppo.py             # PPO curriculum trainer with SubprocVecEnv & TensorBoard (Phase 4)
│   ├── eval_agent.py            # Win rates in every stadium with random builds (Phase 6)
│   ├── eval_balance.py          # Beyblade type balance check (Phase 6)
│   ├── train_self_play.py       # Self-play trainer over frozen generations (Phase 5)
│   ├── watch_agent.py           # Live viewer & headless evaluator for PPO checkpoints (Phase 4)
│   └── eval_tournament.py       # Round-robin Elo tournament over generations & bots (Phase 5)
└── tests/
    ├── test_config.py           # Config defaults, immutability, launch-zone & validation tests (Phase 0)
    ├── test_builds.py           # Build rules, stat effects, patterns & 5/5/5 parity tests (Phase 6)
    ├── test_physics.py          # Physics invariants & stability fuzz tests (Phase 1)
    ├── test_renderer.py         # Headless renderer & play_human.py smoke tests (Phase 2)
    ├── test_env.py              # Gymnasium check_env, symmetry & reward tests (Phase 3)
    ├── test_multi_agent_env.py  # PettingZoo API, seeding, mirror-symmetry & parity tests (Phase 5)
    ├── test_self_play.py        # Snapshot parity, pool sampling & trainer smoke tests (Phase 5)
    ├── test_tournament.py       # Elo fit, loop detection & round-robin tests (Phase 5)
    ├── test_human_vs_ai.py      # Stadium, level, setup screen & full-session tests (Phase 6)
    ├── test_eval_balance.py     # Balance limits, averages & side-swap tests (Phase 6)
    ├── test_varied_training.py  # Observation version 2, random builds & stadiums (Phase 6)
    └── test_training.py         # SubprocVecEnv, train_ppo.py & watch_agent.py smoke tests (Phase 4)
```

## Phased Roadmap

- [x] **Phase 0 (Repo & Config):** Configure `pyproject.toml`, install editable `beyblade-rl`, implement frozen dataclasses in `config.py`, and pass unit tests.
- [x] **Phase 1 (Pure 2D Physics):** Implement `physics.py` and `tests/test_physics.py` invariant tests.
- [x] **Phase 2 (Manual Playtest):** Implement `renderer.py`, `scripts/play_human.py`, and headless/video-init tests (`23/23` passing).
- [x] **Phase 3 (Gymnasium Wrapper):** Implement scripted bots in `opponents.py` and `BeybladeEnv` in `env.py`; zero `check_env` warnings and `~34k steps/s` single-worker headless FPS.
- [x] **Phase 4 (PPO Curriculum):** Implement `scripts/train_ppo.py`, `scripts/watch_agent.py`, and `sb3_utils.py`; trained 1.2M steps (launch-only stage, then a mixed bot pool). On 300 held-out matches per bot with randomized cursor, the seed-42 model wins 84% vs. `StationaryBot`, 88% vs. `ChaserBot`, and 82% vs. `RimAvoiderBot`, launching Green 83% of the time. A second training seed scored 85% / 76% / 73%.
- [x] **Phase 5 (Self-Play):** Implement `BeybladeParallelEnv`, `self_play.py`, `train_self_play.py`, and `eval_tournament.py`. The chosen agent (constant learning rate, seed 7, generation 10) wins 86% vs. `StationaryBot`, 99% vs. `ChaserBot`, 88% vs. `RimAvoiderBot`, and 82% vs. the Phase 4 starting agent (300 held-out matches each), meeting the revised gate. **Known limitations:** the original gate (newer generations consistently beat older ones) was not met, as progress levels off after about 5 generations, and results vary by training seed. A falling learning rate (`--lr-final 1e-5`) won the generation-10 head-to-head on all three seeds tested, but on seed 7 it did worse against the starting agent (65%) and `StationaryBot` (74%), so it stays optional.
- [x] **Phase 6 (Beyblade Types, Stadiums, and Human vs. AI):** Follows [plan 001](docs/001-beyblade-types-stadiums-human-vs-ai.md); all plans are indexed in [docs/change_summary.md](docs/change_summary.md).
  - [x] Step 1: Human vs. AI and five stadiums.
  - [x] Step 2: ATK / DEF / STA builds in the physics engine.
  - [x] Step 3: Beyblade selection, custom builds, and balancing (Hard agent in Classic).
  - [x] Step 4: Retrain the agent for all types and stadiums.
- [ ] **CI:** Run the tests on GitHub for every pull request. Follows [plan 002](docs/002-ci.md).
- [ ] **Later (Optional):** GIF highlights or an optional `mujoco==4.2.0` backend.
