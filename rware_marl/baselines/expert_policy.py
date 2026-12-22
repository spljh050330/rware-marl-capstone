"""A deterministic single-agent RWARE task-execution baseline."""

from __future__ import annotations

from rware.warehouse import Action

from .path_planner import action_from_path, bfs_path


class SingleAgentExpertPolicy:
    """BFS-based policy for pickup, delivery, and post-delivery unloading.

    This policy intentionally reads the simulator's global state. It is an
    oracle-style rule-based baseline, not a decentralized observation policy.
    """

    def __init__(self):
        self.pickup_origin: tuple[int, int] | None = None
        self.last_phase = "idle"

    def reset(self) -> None:
        self.pickup_origin = None
        self.last_phase = "idle"

    @staticmethod
    def _is_requested(base, shelf) -> bool:
        return shelf in base.request_queue

    @staticmethod
    def _goal_xy(goal) -> tuple[int, int]:
        """Return an RWARE goal in (x, y) order.

        Warehouse._make_layout_from_params stores goals as (x, y). The step()
        method later unpacks each tuple as 'for y, x' only to index NumPy arrays
        in [y, x] order; that local variable naming does not change the stored
        tuple convention.
        """
        return int(goal[0]), int(goal[1])

    def _select_requested_shelf(self, base, agent):
        candidates = []
        start = (int(agent.x), int(agent.y))
        for shelf in base.request_queue:
            shelf_pos = (int(shelf.x), int(shelf.y))
            to_shelf = bfs_path(base, start, shelf_pos, carrying=False)
            if to_shelf is None:
                continue

            best_delivery_distance = None
            for goal in base.goals:
                goal_xy = self._goal_xy(goal)
                to_goal = bfs_path(
                    base,
                    shelf_pos,
                    goal_xy,
                    carrying=True,
                    excluded_shelf_id=int(shelf.id),
                    avoid_agents=False,
                )
                if to_goal is not None:
                    distance = len(to_goal) - 1
                    if best_delivery_distance is None or distance < best_delivery_distance:
                        best_delivery_distance = distance

            if best_delivery_distance is None:
                continue
            total_cost = (len(to_shelf) - 1) + best_delivery_distance
            candidates.append((total_cost, int(shelf.id), shelf))

        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1]))
        return candidates[0][2]

    def _unload_target(self, base, agent):
        """Find a reachable non-highway cell for dropping the carried shelf.

        The carried shelf follows the robot and is written into the shelf grid
        at the robot's current position. Therefore, the current cell is a
        valid unload target even though its shelf-layer value equals carried_id.
        Other occupied shelf cells remain invalid.
        """
        height, width = base.grid_size
        start = (int(agent.x), int(agent.y))
        carried_id = int(agent.carrying_shelf.id)

        def is_unload_candidate(x: int, y: int) -> bool:
            if not (0 <= x < width and 0 <= y < height):
                return False
            if bool(base._is_highway(x, y)):
                return False
            shelf_id = int(base.grid[1, y, x])
            return shelf_id == 0 or (
                (x, y) == start and shelf_id == carried_id
            )

        candidates = []
        if self.pickup_origin is not None:
            x, y = self.pickup_origin
            if is_unload_candidate(x, y):
                candidates.append(self.pickup_origin)

        if not candidates:
            for y in range(height):
                for x in range(width):
                    if is_unload_candidate(x, y):
                        candidates.append((x, y))

        reachable = []
        for target in candidates:
            path = bfs_path(
                base,
                start,
                target,
                carrying=True,
                excluded_shelf_id=carried_id,
            )
            if path is not None:
                reachable.append((len(path) - 1, target[1], target[0], path))

        if not reachable:
            return None
        reachable.sort(key=lambda item: (item[0], item[1], item[2]))
        return reachable[0][3]

    def act(self, env) -> Action:
        """Return one RWARE Action enum for the sole controlled robot."""
        base = env.unwrapped
        if len(base.agents) != 1:
            raise ValueError(
                "SingleAgentExpertPolicy requires exactly one RWARE agent."
            )

        agent = base.agents[0]
        position = (int(agent.x), int(agent.y))
        carried = agent.carrying_shelf

        if carried is None:
            target = self._select_requested_shelf(base, agent)
            if target is None:
                self.last_phase = "no_reachable_request"
                return Action.NOOP

            target_pos = (int(target.x), int(target.y))
            if position == target_pos:
                self.pickup_origin = target_pos
                self.last_phase = "pickup"
                return Action.TOGGLE_LOAD

            path = bfs_path(base, position, target_pos, carrying=False)
            self.last_phase = "to_shelf"
            return action_from_path(agent, path)

        if self._is_requested(base, carried):
            best_path = None
            best_key = None
            for goal in base.goals:
                goal_xy = self._goal_xy(goal)
                path = bfs_path(
                    base,
                    position,
                    goal_xy,
                    carrying=True,
                    excluded_shelf_id=int(carried.id),
                )
                if path is not None:
                    key = (len(path), goal_xy[1], goal_xy[0])
                    if best_key is None or key < best_key:
                        best_key, best_path = key, path

            self.last_phase = "to_goal"
            if best_path is None:
                return Action.NOOP
            return action_from_path(agent, best_path)

        # RWARE removes the delivered shelf from request_queue but keeps it
        # attached to the robot until a later TOGGLE_LOAD on a non-highway cell.
        unload_path = self._unload_target(base, agent)
        if unload_path is None:
            self.last_phase = "unload_unreachable"
            return Action.NOOP

        unload_pos = unload_path[-1]
        if position == unload_pos:
            self.last_phase = "unload"
            return Action.TOGGLE_LOAD

        self.last_phase = "to_unload"
        return action_from_path(agent, unload_path)
