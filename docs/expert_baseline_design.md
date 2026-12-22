# Single-Agent BFS Expert Baseline

## Purpose

Establish a deterministic, rule-based reference policy before extending the
warehouse experiments to multiple robots or revisiting PPO. This baseline
separates path-planning and task-execution correctness from multi-agent
coordination.

## Environment

- Environment ID: `rware-tiny-1ag-v2`
- Agents: 1
- Request queue size: 1 (set explicitly)
- Reward: GLOBAL
- Maximum episode steps: 500
- Planner: Breadth-First Search (BFS)

## Task cycle

1. Select the requested shelf.
2. Navigate to the shelf while unloaded.
3. Pick it up with TOGGLE_LOAD.
4. Navigate to a goal while loaded.
5. Detect delivery when the carried shelf is no longer in request_queue.
6. Navigate to the now-empty, non-highway pickup cell and unload.
7. Repeat.

The unload step is required because RWARE does not automatically clear
`agent.carrying_shelf` when a requested shelf is delivered.

## Privileged-state caveat

The expert reads `env.unwrapped` (global grid, request queue, goals, and agent
state). It is an oracle-style simulator baseline, not a policy constrained to
the agent's local observation. If used to generate demonstrations for behavior
cloning, this information asymmetry must be documented and the student policy's
input must be explicitly defined.

## Initial validation

Run 20 paired-seed episodes against Random. This is a functional baseline
check, not a statistically sufficient final comparison. Inspect delivery
counts, action ratios, and phase counts before increasing the evaluation to
100 or more episodes.
