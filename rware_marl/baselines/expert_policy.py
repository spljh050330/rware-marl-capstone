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

    def _select_requested_shelf(self, base, agent):
        candidates = []
        start = (int(agent.x), int(agent.y))
        for shelf in base.request_queue:
            shelf_pos = (int(shelf.x), int(shelf.y))
            to_shelf = bfs_path(base, start, shelf_pos, carrying=False)
            if to_shelf is None:
                continue

            best_delivery_distance = None
            for goal in base.goals:  # RWARE stores goals as (x, y).
                to_goal = bfs_path(
                    base,
                    shelf_pos,
                    (int(goal[0]), int(goal[1])),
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
        """Prefer the pickup cell, which became empty when the shelf was lifted."""
        height, width = base.grid_size
        candidates = []
        if self.pickup_origin is not None:
            x, y = self.pickup_origin
            if (
                0 <= x < width
                and 0 <= y < height
                and not bool(base._is_highway(x, y))
                and int(base.grid[1, y, x]) == 0
            ):
                candidates.append(self.pickup_origin)

        if not candidates:
            for y in range(height):
                for x in range(width):
                    if not bool(base._is_highway(x, y)) and int(base.grid[1, y, x]) == 0:
                        candidates.append((x, y))

        start = (int(agent.x), int(agent.y))
        reachable = []
        carried_id = int(agent.carrying_shelf.id)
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

    def act(self, env) -> int:
        """Return one integer RWARE action for the sole controlled robot."""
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
                return int(Action.NOOP)

            target_pos = (int(target.x), int(target.y))
            if position == target_pos:
                # Save the now-empty shelf cell for post-delivery unloading.
                self.pickup_origin = target_pos
                self.last_phase = "pickup"
                return int(Action.TOGGLE_LOAD)

            path = bfs_path(base, position, target_pos, carrying=False)
            self.last_phase = "to_shelf"
            return int(action_from_path(agent, path))

        if self._is_requested(base, carried):
            # The requested shelf is still in the queue: deliver it to a goal.
            best_path = None
            best_key = None
            for goal in base.goals:
                path = bfs_path(
                    base,
                    position,
                    (int(goal[0]), int(goal[1])),
                    carrying=True,
                    excluded_shelf_id=int(carried.id),
                )
                if path is not None:
                    key = (len(path), int(goal[1]), int(goal[0]))
                    if best_key is None or key < best_key:
                        best_key, best_path = key, path

            self.last_phase = "to_goal"
            if best_path is None:
                return int(Action.NOOP)
            return int(action_from_path(agent, best_path))

        # The shelf is no longer requested: delivery has occurred. RWARE keeps
        # it attached to the robot until it is dropped on a non-highway cell.
        unload_path = self._unload_target(base, agent)
        if unload_path is None:
            self.last_phase = "unload_unreachable"
            return int(Action.NOOP)

        unload_pos = unload_path[-1]
        if position == unload_pos:
            self.last_phase = "unload"
            return int(Action.TOGGLE_LOAD)

        self.last_phase = "to_unload"
        return int(action_from_path(agent, unload_path))
