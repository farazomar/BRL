# 001: Beyblade Types, Stadiums, and Human vs. AI

**Status:** Done on 2027-01-02. Approved on 2026-12-27. All four steps are merged. Step 4 met its targets under a balance rule revised on 2026-12-30. Its agent, trained further against Green launches, is Hard in every stadium, and all five stadiums are balanced. Step 1 was played by hand on 2026-12-27 and felt good; the final balance and Hard agent have only been measured with agents and bots.

## Goal

Before a match, the player chooses a Beyblade, a stadium, and an opponent. The Beyblade's ATK, DEF, and STA decide how it launches, moves, hits, and lasts.

![Mockup of the match setup screen](images/match-setup-mockup.png)

## Decisions

Approved as recommended on 2026-12-27.

| # | Question | Decision |
| --- | --- | --- |
| 1 | How are Beyblades chosen? | Four ready-made ones, plus a custom build with 15 points |
| 2 | How is the attack pattern chosen? | Automatically: a stat of 8 or 9 sets the pattern |
| 3 | Can the two trained agent files go in the repo? | Yes. They are about 84 KB each, and without it Human vs. AI only works on a machine that has trained the agent |
| 4 | Are the names fine? | Striker, Bastion, Marathon, Vanguard (original names, not from the Beyblade brand) |

## What changes in the rules

- **"Identical tops" ends.** This is core rule 1 in `PROJECT_PLAN.md`. The replacement: every Beyblade spends the same 15 points. The rule is edited when step 2 is built.
- **The current agent needs retraining.** It cannot see stats or stadium settings. Until step 4 it plays every match as if it were in today's arena with today's Beyblade.

## Design

### Beyblades

Each stat runs from 1 to 9, and the total is always 15.

| Beyblade | Type | ATK | DEF | STA | Pattern |
| --- | --- | :---: | :---: | :---: | --- |
| Striker | Attack | 8 | 4 | 3 | Rush |
| Bastion | Defense | 3 | 8 | 4 | Anchor |
| Marathon | Stamina | 4 | 3 | 8 | Orbit |
| Vanguard | Balance | 5 | 5 | 5 | Free |
| Custom | Your build | 1–9 | 1–9 | 1–9 | Set by a stat of 8 or 9 |

**5 is neutral.** A 5/5/5 Beyblade behaves exactly like today's, so existing results stay comparable.

### What each stat does

Effect at the lowest (1) and highest (9) value, relative to today's Beyblade. These are the values tuned for all five stadiums on 2027-01-01.

| Stat | Affects | At 1 | At 9 |
| --- | --- | :---: | :---: |
| ATK | Launch speed | -16% | +16% |
| ATK | Steering force | -14% | +14% |
| ATK | Spin damage dealt | -29% | +29% |
| DEF | Weight (harder to push) | -15% | +15% |
| DEF | Spin damage taken, from hits and walls | +47% | -47% |
| STA | Spin decay over time | +2.1% | -2.1% |

Launch timing still matters: the Green, Yellow, and Red zones set what share of the Beyblade's launch speed and spin is used.

### Attack patterns

A pattern is how a Beyblade moves by itself. The player's steering is added on top.

| Pattern | Movement | Given when |
| --- | --- | --- |
| Rush | Launches inward and sweeps across the arena | ATK is 8 or 9 |
| Anchor | Pulled toward the centre, with extra grip so it settles there | DEF is 8 or 9 |
| Orbit | Launches wide and circles the bowl | STA is 8 or 9 |
| Free | Today's movement | No stat reaches 8 |

With 15 points, only one stat can reach 8, so there are never ties. The sweeping force fades as spin drops.

### Stadiums

![The five stadium presets](images/stadium-presets.png)

| Stadium | Bowl pull | KO pockets | Wall | Ring-out over the rim |
| --- | :---: | :---: | :---: | --- |
| Classic | 3.5 | 2 | 0.65 bounce | Above speed 2.8 |
| Four Gates | 3.5 | 4, narrower | 0.65 bounce | Above speed 2.8 |
| Fortress | 3.5 | None | 0.80 bounce | Never |
| Deep Bowl | 6.0 | 2 | 0.65 bounce | Above speed 2.8 |
| Flat Ring | 2.8 | 2 | 0.65 bounce | Above speed 2.4 |

All five already run on today's engine with no physics changes. Classic, Deep Bowl, and Flat Ring currently look identical on screen, so the renderer will draw bowl depth and give each stadium its own colours.

### Opponents

| Level | Opponent |
| --- | --- |
| Easy | Scripted `ChaserBot` |
| Medium | Phase 4 agent |
| Hard | Self-play agent trained in every stadium with every Beyblade (step 4) |

These levels are provisional until people have played them. The setup screen marks Medium outside Classic as "AI not trained for this stadium".

## What a prototype showed

A throwaway prototype tested these numbers before this plan was written.

**The starting stats are not balanced, and the winner depends on who is steering.** Average score over 120 matches, with the same pilot on both sides:

| Matchup | `ChaserBot` | `RimAvoiderBot` | Trained agent |
| --- | :---: | :---: | :---: |
| Attack vs. Stamina | 100% | 100% | 12% |
| Stamina vs. Defense | 0% | 0% | 94% |
| Defense vs. Attack | 0% | 0% | 56% |
| Balance vs. Balance (control) | 52% | 45% | 51% |

A second set with stronger attack and weaker stamina was also unbalanced. The bots repeat nearly the same match, which exaggerates their results, so balance must be judged with skilled play.

**The current agent does not handle every stadium.** Win rate over 100 matches, always as Player 1:

| Stadium | vs. `RimAvoiderBot` | vs. `ChaserBot` |
| --- | :---: | :---: |
| Classic | 82% | 99% |
| Four Gates | 69% | 74% |
| Fortress | **4%** | 98% |
| Deep Bowl | 90% | 100% |
| Flat Ring | 51% | 97% |

It relies on ring-outs, which Fortress does not have.

## Implementation steps

Each step is a separate PR and waits for approval before the next one starts.

### Step 1: Human vs. AI and stadium choice

- `stadiums.py` (new): the five presets by name.
- `play_human.py`: a setup screen with stadium and opponent, plus `--stadium` and `--opponent` options.
- `renderer.py`: bowl depth and colours per stadium; show only the controls that work in the current window.
- Add the Medium and Hard agent files to the package.

**Done when:** a person can finish a match against every opponent in every stadium, and the live window has been checked by hand.

### Step 2: Beyblade types in the physics engine

- `builds.py` (new): stats, the 15-point rule, patterns, and the conversion to physics values.
- `physics.py`: separate values for each player instead of one shared set. Collisions account for weight, and the bowl acts like gravity, so a heavy Beyblade is not pulled in more slowly.

**Done when:** two 5/5/5 Beyblades reproduce today's matches exactly, every stat has a test showing it moves the right value in the right direction, and all existing tests pass.

### Step 3: Selection, custom builds, and balancing

- Setup screen: Beyblade cards, a custom build editor, and the opponent's Beyblade.
- `scripts/eval_balance.py` (new): plays every type against every other and prints the table.
- Tune the starting values.

**Done when:** with the trained agent on both sides in Classic, each ready-made type averages 40–60% across the other three, and no single matchup is worse than 30–70%.

**Result:** met, with the values used at the time (step 4 changed them). Hard agent on both sides, Classic, 400 matches per matchup that were not used for tuning. Each cell is the row's score against the column (a draw counts as half):

| | Striker | Bastion | Marathon | Vanguard | Average |
| --- | :---: | :---: | :---: | :---: | :---: |
| Striker | – | 41% | 40% | 68% | 50% |
| Bastion | 59% | – | 51% | 34% | 48% |
| Marathon | 60% | 49% | – | 35% | 48% |
| Vanguard | 31% | 66% | 65% | – | 54% |

Vanguard vs. Striker is close to the 30% limit: 34% on an earlier set of 400 matches and 31% here.

The balance holds only for this agent in Classic. Average score elsewhere, 200 matches per matchup:

| Pilot and stadium | Striker | Bastion | Marathon | Vanguard |
| --- | :---: | :---: | :---: | :---: |
| Hard, Four Gates | 35% | 38% | 74% | 53% |
| Hard, Fortress | 6% | 51% | 91% | 52% |
| Hard, Deep Bowl | 15% | 35% | 90% | 60% |
| Hard, Flat Ring | 39% | 85% | 59% | 17% |
| Medium, Classic | 27% | 32% | 79% | 61% |
| Easy, Classic | 67% | 78% | 17% | 38% |

These agents were trained only in Classic with 5/5/5 Beyblades, so step 4 must measure all of this again.

### Step 4: Retrain the agent

- `env.py`: a new observation version that adds both players' stats and patterns, and the stadium's settings. The old version stays, so existing agents still load.
- Train with random types and stadiums, then run self-play.
- Repeat the balance check with the new agent and retune if needed.

**Done when:** on held-out matches, the agent wins at least 75% against each scripted bot in every stadium, using random types, and the step 3 balance limits still hold.

**Balance rule revised on 2026-12-30.** The limits stay at 40–60% and 30–70%, but the score is now the average over four strong agents, with every agent playing every agent. With one agent on both sides, the result mostly shows that agent's habits: Vanguard scored between 11% and 92% against Bastion with the same values, depending on the agent.

**Result:** met. The agent is seed 123, generation 4 of the last training run below. Win rate on 1,000 held-out matches per cell, random types:

| Stadium | Stationary | Chaser | RimAvoider | Hard (for comparison) |
| --- | :---: | :---: | :---: | :---: |
| Classic | 82% | 99% | 94% | 40% |
| Four Gates | 84% | 94% | 92% | 50% |
| Fortress | 83% | 97% | 83% | 86% |
| Deep Bowl | 83% | 99% | 92% | 46% |
| Flat Ring | 84% | 96% | 92% | 78% |

Balance in Classic, average over Hard, the new agent, and two other step 4 agents, 400 held-out matches per matchup:

| | Striker | Bastion | Marathon | Vanguard | Average |
| --- | :---: | :---: | :---: | :---: | :---: |
| Striker | – | 48% | 43% | 49% | 46% |
| Bastion | 52% | – | 32% | 49% | 45% |
| Marathon | 57% | 68% | – | 52% | 59% |
| Vanguard | 51% | 51% | 48% | – | 50% |

Marathon is close to both limits. The values were tuned with the new agent's parent in its place; that group averaged 49–52%.

How the agent was trained: 300,000 launch-only steps and 5 million steps against the scripted bots with random types and stadiums (seed 7), then, after the values changed, up to 3 million more with 80% of matches against the bots. The chosen generation came after 2 million of those.

**Known limitations:**

- Single agents are still unbalanced in Classic. Average for Striker / Bastion / Marathon / Vanguard: Hard 61 / 56 / 32 / 51%, the new agent 30 / 70 / 66 / 34%.
- Other stadiums, measured before the last training run (192 matches per matchup): Deep Bowl is within the limits; Flat Ring, Four Gates, and Fortress are not. Marathon averages 75% in Fortress and 67% in Four Gates.
- Results vary by seed. Of three seeds in the first long run, only one passed 75%, and it is the parent of all three last runs. More training did not always help: later generations of the chosen run fell to 70–72% in their worst cell.
- The new agent still loses to Hard in Classic.

**In the game (2027-01-01):** Hard uses the new agent in Fortress and Flat Ring, where it beats the older one 86% and 78% of the time. The older agent stays in Classic, where it wins, and in Four Gates and Deep Bowl, where the two are about even (50% and 46%).

In those two stadiums, a player who launches Green and never steers still beats the new Hard 35% of the time in Fortress and 30% in Flat Ring (400 matches each, ready-made Beyblades). The older agent lost 59% and 44%. Marathon is the strongest pick: the new Hard wins only 32% and 21% against it.

**Green-launch training (2027-01-01):** the stationary and chaser bots usually launch Yellow, so the agent had little practice against good launches. Two new practice bots, `green_stationary` and `green_chaser`, wait for Green; the original bots are unchanged. Two more training rounds of three seeds each replaced the Fortress and Flat Ring agent (round 2, seed 1007, generation 2).

| | Previous agent | New agent |
| --- | :---: | :---: |
| Wins against `green_stationary`, average of all stadiums | 53% | 72% |
| Lowest win rate against an original bot (target 75%) | 82% | 78% |
| Player wins in Fortress: Green launch, no steering | 33% | 0% |
| Player wins in Flat Ring: Green launch, no steering | 28% | 11% |
| Player wins in Fortress: steering like RimAvoider | 1% | 12% |
| Player wins in Flat Ring: steering like RimAvoider | 1% | 10% |

The trade-offs were accepted because beating Hard without steering is the worse flaw:

- In direct matches, the new agent loses to the previous one in Fortress (44% to 56%) and is even in Flat Ring (49% to 47%).
- An idle Marathon still does well: the new agent wins only 54% in Fortress, where most of the rest are draws, and 26% in Flat Ring. This looks like a balance problem.
- Only one of the three seeds in the second round passed the 75% target.
- The balance tables above were measured with the previous agent.

### Balance in all five stadiums (2027-01-01)

Same limits and rule as step 4, now in every stadium, with the current Hard agent in the group of four. With the step 4 values, Marathon averaged 73% in Fortress and 70% in Four Gates, and Striker 28% and 34%.

No single set of values passed everywhere with the original Flat Ring, so its pull went from 2.2 to 2.8. Average per type, 800 held-out matches per matchup:

| Stadium | Striker | Bastion | Marathon | Vanguard |
| --- | :---: | :---: | :---: | :---: |
| Classic | 54% | 48% | 46% | 52% |
| Four Gates | 45% | 53% | 52% | 50% |
| Fortress | 40% | 48% | 52% | 59% |
| Deep Bowl | 58% | 48% | 45% | 49% |
| Flat Ring | 49% | 58% | 43% | 50% |

Every matchup is within 30–70%; the most one-sided are 36–64%.

**Exploit check, new.** An earlier set passed the balance limits, but Bastion steered by `RimAvoiderBot` beat Hard every time in Fortress, because no trained agent steers that way. New values must now also be checked with the simple bots playing every type. With the final values, Hard scores at least 58% against each of four bots with each type in every stadium (160 matches each).

Hard did not need retraining. Its lowest win rate against an original bot is 80% (1,000 held-out matches per cell, random types).

**Known limitations:** Fortress is close to both limits. Stamina is very sensitive: changing its effect from 2% to 3% unbalances Fortress and Four Gates. Replacing an agent in the group of four can also move the averages.

### Newer Hard agent in Four Gates (2027-01-02)

Hard now uses the newer agent in Four Gates too. Hard's wins / losses there, 1,000 matches per cell with random types; the rest are draws:

| Opponent | Older agent | Newer agent |
| --- | :---: | :---: |
| `stationary` | 80% / 16% | 91% / 7% |
| `chaser` | 75% / 23% | 98% / 2% |
| `rim_avoider` | 56% / 41% | 97% / 3% |
| `green_stationary` | 47% / 47% | 74% / 16% |
| `green_chaser` | 62% / 37% | 97% / 3% |

In game conditions (1,600 matches), a player who launches Green and never steers wins 5% of the time, down from 41%.

**Trade-off:** in direct matches the newer agent loses to the older one, 41% to 52%. It was chosen because the older one loses too often to simple play. Classic and Deep Bowl were compared next.

### Newer Hard agent in every stadium (2027-01-02)

Hard now uses the newer agent in Classic and Deep Bowl too, so it is the same agent everywhere. Hard's wins / losses, 500 matches per cell with random types (1,000 for the last row); the rest are draws:

| Opponent | Classic, older | Classic, newer | Deep Bowl, older | Deep Bowl, newer |
| --- | :---: | :---: | :---: | :---: |
| `stationary` | 84% / 13% | 91% / 6% | 83% / 13% | 90% / 7% |
| `chaser` | 85% / 14% | 99% / 1% | 82% / 17% | 99% / 1% |
| `rim_avoider` | 58% / 38% | 96% / 3% | 58% / 37% | 95% / 3% |
| `green_stationary` | 65% / 29% | 78% / 9% | 64% / 29% | 69% / 14% |
| `green_chaser` | 81% / 18% | 99% / 1% | 78% / 22% | 99% / 1% |
| Newer against older | | 49% / 42% | | 45% / 45% |

In game conditions, the older agent won only 2% in Classic and 0% in Deep Bowl against Bastion steered like `rim_avoider`; the newer one won every match (125 each).

**Trade-off:** in Deep Bowl, in game conditions, Hard now wins 78% instead of 89% against a player who launches Green and never steers, and 53% if that player uses Striker.

The older agent stays in `agents/hard.npz`, because the balance check uses it in the group of four. In the evaluation scripts, `hard` now means the newer agent.

## Risks

| Risk | Plan |
| --- | --- |
| Types cannot be balanced for every skill level | Balance for the trained agent first, then check with human play |
| Balance shifts after retraining | Step 4 repeats the balance check |
| One agent cannot learn every stadium | Train on Classic first and add the others gradually |
| Training results vary by seed, as in Phase 5 | Train at least three seeds and choose by tournament and minimum win rates |

## Not included

Online play, unlockable parts, saved custom builds, sound, and 3D.
