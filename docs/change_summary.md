# Change Summary

The index of every implementation plan for this project. Plans live in this folder. The original spec and Phases 0–5 are in [PROJECT_PLAN.md](../PROJECT_PLAN.md).

## Plans

| # | Plan | Status | Created | Updated |
| --- | --- | --- | --- | --- |
| 001 | [Beyblade types, stadiums, and Human vs. AI](001-beyblade-types-stadiums-human-vs-ai.md) | Done | 2026-12-27 | 2027-01-02 |
| 002 | [Automatic tests on GitHub (CI)](002-ci.md) | In progress (workflow in review) | 2027-01-02 | 2027-01-02 |

Status is one of: **Proposed** (waiting for approval), **Approved**, **In progress**, **Done**, **Dropped**.

## Summaries

### 001: Beyblade types, stadiums, and Human vs. AI

Play against the trained agent, choose one of five stadiums, and choose a Beyblade whose ATK, DEF, and STA set its launch speed, damage, spin life, and attack pattern. Built in four steps, each with its own PR:

1. Human vs. AI and stadium choice
2. Beyblade types in the physics engine
3. Beyblade selection, custom builds, and balancing
4. Retrain the agent for all types and stadiums

### 002: Automatic tests on GitHub (CI)

Run the full test suite on GitHub for every pull request and every push to `master`.

## Adding a plan

1. Create `docs/NNN-short-name.md` with the next number.
2. Add a row to the table and a short summary above.
3. Update the status and date here whenever the plan changes.
