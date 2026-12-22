"""Unit tests for BFS planning, direction conversion, and expert task selection."""

import unittest
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import rware

from rware_marl.baselines.path_planner import (
    action_from_path,
    action_toward_direction,
    bfs_path,
    direction_for_step,
)
from rware_marl.baselines.expert_policy import SingleAgentExpertPolicy
from rware.warehouse import Action, Direction, RewardType


class FakeBase:
    def __init__(self, height=4, width=5):
        self.grid_size = (height, width)
        self.grid = np.zeros((2, height, width), dtype=np.int32)


class PathPlannerTests(unittest.TestCase):
    def test_bfs_returns_shortest_path(self):
        base = FakeBase()
        path = bfs_path(base, (0, 0), (4, 3), avoid_agents=False)
        self.assertIsNotNone(path)
        self.assertEqual(len(path) - 1, 7)
        self.assertEqual(path[0], (0, 0))
        self.assertEqual(path[-1], (4, 3))

    def test_loaded_robot_cannot_cross_stationary_shelf(self):
        base = FakeBase(height=3, width=3)
        base.grid[1, 0, 1] = 7
        path = bfs_path(base, (0, 0), (2, 0), carrying=True, avoid_agents=False)
        self.assertIsNotNone(path)
        self.assertNotIn((1, 0), path)

    def test_unloaded_robot_can_cross_shelf_cell(self):
        base = FakeBase(height=3, width=3)
        base.grid[1, 0, 1] = 7
        path = bfs_path(base, (0, 0), (2, 0), carrying=False, avoid_agents=False)
        self.assertEqual(path, [(0, 0), (1, 0), (2, 0)])

    def test_carried_shelf_is_not_an_obstacle(self):
        base = FakeBase(height=3, width=3)
        base.grid[1, 0, 1] = 7
        path = bfs_path(
            base, (0, 0), (2, 0), carrying=True, excluded_shelf_id=7,
            avoid_agents=False,
        )
        self.assertEqual(path, [(0, 0), (1, 0), (2, 0)])

    def test_direction_mapping_and_turn(self):
        self.assertEqual(direction_for_step((1, 1), (2, 1)), Direction.RIGHT)
        self.assertEqual(
            action_toward_direction(Direction.UP, Direction.RIGHT), Action.RIGHT
        )
        self.assertEqual(
            action_toward_direction(Direction.UP, Direction.LEFT), Action.LEFT
        )
        self.assertEqual(
            action_toward_direction(Direction.DOWN, Direction.UP), Action.RIGHT
        )

    def test_action_from_path_returns_rware_enum(self):
        agent = SimpleNamespace(x=1, y=1, dir=Direction.UP)
        action = action_from_path(agent, [(1, 1), (2, 1)])
        self.assertIs(action, Action.RIGHT)

    def test_expert_returns_enum_not_int(self):
        fake_agent = SimpleNamespace(x=1, y=1, carrying_shelf=None)
        fake_base = SimpleNamespace(agents=[fake_agent], request_queue=[])
        fake_env = SimpleNamespace(unwrapped=fake_base)
        policy = SingleAgentExpertPolicy()
        self.assertIs(policy.act(fake_env), Action.NOOP)

    def test_goal_coordinates_are_xy_and_requested_shelf_is_reachable(self):
        # Tiny RWARE uses grid_size=(11, 10) and stores goals as (x, y):
        # (4, 10), (5, 10). Reversing them produces out-of-bounds x=10.
        base = FakeBase(height=11, width=10)
        base.goals = [(4, 10), (5, 10)]
        shelf = SimpleNamespace(x=2, y=2, id=1)
        base.request_queue = [shelf]
        base.grid[1, shelf.y, shelf.x] = shelf.id
        agent = SimpleNamespace(x=1, y=2)

        policy = SingleAgentExpertPolicy()
        selected = policy._select_requested_shelf(base, agent)
        self.assertIs(selected, shelf)

    def test_expert_unloads_when_carried_shelf_occupies_current_cell(self):
        base = FakeBase(height=3, width=3)
        base._is_highway = lambda x, y: False
        carried = SimpleNamespace(id=7)
        agent = SimpleNamespace(
            x=1, y=1, dir=Direction.UP, carrying_shelf=carried
        )
        base.agents = [agent]
        base.request_queue = []
        base.grid[1, 1, 1] = carried.id

        env = SimpleNamespace(unwrapped=base)
        policy = SingleAgentExpertPolicy()
        policy.pickup_origin = (1, 1)

        action = policy.act(env)

        self.assertIs(action, Action.TOGGLE_LOAD)
        self.assertEqual(policy.last_phase, "unload")

    def test_unload_does_not_treat_another_shelf_as_carried_shelf(self):
        base = FakeBase(height=3, width=3)
        # Only the agent's current cell is a valid non-highway candidate.
        # Since it contains a different shelf ID, no unload target should exist.
        base._is_highway = lambda x, y: (x, y) != (1, 1)
        carried = SimpleNamespace(id=7)
        agent = SimpleNamespace(x=1, y=1, carrying_shelf=carried)
        base.grid[1, 1, 1] = 8  # A different stationary shelf ID.

        policy = SingleAgentExpertPolicy()
        policy.pickup_origin = (1, 1)

        self.assertIsNone(policy._unload_target(base, agent))

    def test_seeded_tiny_environment_expert_does_not_idle_from_bad_goal_coordinates(self):
        env = gym.make(
            "rware-tiny-1ag-v2",
            request_queue_size=1,
            reward_type=RewardType.GLOBAL,
            max_steps=500,
        )
        try:
            env.reset(seed=42)
            base = env.unwrapped
            height, width = base.grid_size
            for goal_x, goal_y in base.goals:
                self.assertGreaterEqual(goal_x, 0)
                self.assertLess(goal_x, width)
                self.assertGreaterEqual(goal_y, 0)
                self.assertLess(goal_y, height)

            policy = SingleAgentExpertPolicy()
            action = policy.act(env)
            self.assertIsInstance(action, Action)
            self.assertIsNot(action, Action.NOOP)
            self.assertIn(policy.last_phase, {"to_shelf", "pickup"})
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
