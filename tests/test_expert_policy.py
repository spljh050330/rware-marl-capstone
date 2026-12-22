"""Unit tests for BFS planning, direction conversion, and action types."""

import unittest
from types import SimpleNamespace

import numpy as np

from rware_marl.baselines.path_planner import (
    action_toward_direction,
    bfs_path,
    direction_for_step,
)
from rware_marl.baselines.expert_policy import SingleAgentExpertPolicy
from rware.warehouse import Action, Direction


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
        from rware_marl.baselines.path_planner import action_from_path
        agent = SimpleNamespace(x=1, y=1, dir=Direction.UP)
        action = action_from_path(agent, [(1, 1), (2, 1)])
        self.assertIs(action, Action.RIGHT)

    def test_expert_returns_enum_not_int(self):
        # A small protocol fake is sufficient because this test only checks the
        # no-request fallback path.
        fake_agent = SimpleNamespace(x=1, y=1, carrying_shelf=None)
        fake_base = SimpleNamespace(agents=[fake_agent], request_queue=[])
        fake_env = SimpleNamespace(unwrapped=fake_base)
        policy = SingleAgentExpertPolicy()
        self.assertIs(policy.act(fake_env), Action.NOOP)


if __name__ == "__main__":
    unittest.main()
