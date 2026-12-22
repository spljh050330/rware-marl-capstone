from collections import deque

import gymnasium as gym


class PotentialRewardShapingWrapper(gym.Wrapper):
    """
    Team-level potential-based reward shaping for RWARE.

    The policy observation is unchanged. The wrapper reads the simulator's
    full state only to calculate a training reward:

        r' = r + alpha * (gamma * Phi(s') - Phi(s))

    Potential is based on:
      1) distance from free agents to requested shelves,
      2) loaded path distance from requested shelves/carriers to a goal,
      3) distance for a carrier holding an already-delivered shelf to a
         non-highway cell where it can unload.

    This is privileged training-time reward information, not an observation
    supplied to the actor.
    """

    def __init__(
        self,
        env,
        gamma=0.99,
        alpha=1.0,
        carry_bonus=0.25,
    ):
        super().__init__(env)
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.carry_bonus = float(carry_bonus)
        self._potential = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._potential = self._compute_potential()
        return obs, info

    def step(self, action):
        if self._potential is None:
            raise RuntimeError("Call reset() before step().")

        potential_before = self._potential

        obs, base_rewards, terminated, truncated, info = self.env.step(action)
        base_rewards = [float(x) for x in base_rewards]

        done = bool(terminated or truncated)
        potential_after = 0.0 if done else self._compute_potential()

        shaping_reward = self.alpha * (
            self.gamma * potential_after - potential_before
        )

        shaped_rewards = [
            reward + shaping_reward for reward in base_rewards
        ]

        info = dict(info or {})
        info["reward_shaping"] = {
            "base_team_reward": sum(base_rewards) / max(1, len(base_rewards)),
            "shaping_reward": float(shaping_reward),
            "potential_before": float(potential_before),
            "potential_after": float(potential_after),
            "potential_delta": float(potential_after - potential_before),
        }

        self._potential = potential_after

        return (
            obs,
            shaped_rewards,
            terminated,
            truncated,
            info,
        )

    @staticmethod
    def _manhattan(a, b):
        return abs(int(a[0]) - int(b[0])) + abs(int(a[1]) - int(b[1]))

    def _bfs_distance(self, start, target_predicate, target_shelf=None):
        """
        Shortest path for a robot carrying a shelf.

        Stationary shelves block a loaded robot. The target_shelf is excluded
        from the blocked set because it is either the shelf being picked up
        or the shelf currently carried by the agent.
        """
        base = self.unwrapped
        height, width = base.grid_size

        start = (int(start[0]), int(start[1]))
        blocked = {
            (int(shelf.x), int(shelf.y))
            for shelf in base.shelfs
            if shelf is not target_shelf
        }

        if start in blocked:
            return 2 * (height + width)

        queue = deque([(start, 0)])
        visited = {start}

        while queue:
            (x, y), distance = queue.popleft()

            if target_predicate(x, y):
                return distance

            for nx, ny in (
                (x + 1, y),
                (x - 1, y),
                (x, y + 1),
                (x, y - 1),
            ):
                point = (nx, ny)

                if not (0 <= nx < width and 0 <= ny < height):
                    continue
                if point in visited or point in blocked:
                    continue

                visited.add(point)
                queue.append((point, distance + 1))

        # Encode an unreachable target as the maximum task cost so it maps
        # to zero normalized progress instead of an arbitrary mid-range value.
        return 2 * (height + width)

    def _distance_to_goal(self, start, target_shelf):
        base = self.unwrapped
        goals = {tuple(map(int, goal)) for goal in base.goals}
        return self._bfs_distance(
            start,
            lambda x, y: (x, y) in goals,
            target_shelf=target_shelf,
        )

    def _distance_to_drop_cell(self, start, carried_shelf):
        base = self.unwrapped
        return self._bfs_distance(
            start,
            lambda x, y: not bool(base._is_highway(x, y)),
            target_shelf=carried_shelf,
        )

    def _compute_potential(self):
        base = self.unwrapped
        requested_shelves = list(base.request_queue)
        agents = list(base.agents)

        if not requested_shelves:
            return 0.0

        height, width = base.grid_size
        max_task_cost = max(1.0, float(2 * (height + width)))

        requested_ids = {id(shelf) for shelf in requested_shelves}
        carried_requested = []
        uncarried_requested = []

        for shelf in requested_shelves:
            carrier = next(
                (
                    agent
                    for agent in agents
                    if agent.carrying_shelf is shelf
                ),
                None,
            )
            if carrier is None:
                uncarried_requested.append(shelf)
            else:
                carried_requested.append((shelf, carrier))

        task_costs = []

        # Requested shelves already being carried: progress is measured
        # along a loaded path to the nearest delivery goal.
        for shelf, carrier in carried_requested:
            distance = self._distance_to_goal(
                (carrier.x, carrier.y),
                target_shelf=shelf,
            )
            task_costs.append(min(float(distance), max_task_cost))

        # Agents carrying a shelf that is no longer requested have already
        # delivered it. They must reach a non-highway cell to unload before
        # they can collect another requested shelf.
        for agent in agents:
            shelf = agent.carrying_shelf
            if shelf is not None and id(shelf) not in requested_ids:
                distance = self._distance_to_drop_cell(
                    (agent.x, agent.y),
                    carried_shelf=shelf,
                )
                task_costs.append(min(float(distance), max_task_cost))

        # Free agents are assigned to uncarried requested shelves.
        free_agents = [
            agent for agent in agents
            if agent.carrying_shelf is None
        ]

        if uncarried_requested:
            delivery_distances = {
                id(shelf): self._distance_to_goal(
                    (shelf.x, shelf.y),
                    target_shelf=shelf,
                )
                for shelf in uncarried_requested
            }

            candidate_pairs = []
            for agent_index, agent in enumerate(free_agents):
                for shelf_index, shelf in enumerate(uncarried_requested):
                    approach_distance = self._manhattan(
                        (agent.x, agent.y),
                        (shelf.x, shelf.y),
                    )
                    total_cost = (
                        approach_distance
                        + delivery_distances[id(shelf)]
                    )
                    candidate_pairs.append(
                        (
                            float(total_cost),
                            agent_index,
                            shelf_index,
                        )
                    )

            # Greedy one-to-one assignment prevents both robots from being
            # rewarded for approaching the same requested shelf.
            candidate_pairs.sort(key=lambda item: item[0])
            assigned_agents = set()
            assigned_shelves = set()

            for cost, agent_index, shelf_index in candidate_pairs:
                if (
                    agent_index in assigned_agents
                    or shelf_index in assigned_shelves
                ):
                    continue

                assigned_agents.add(agent_index)
                assigned_shelves.add(shelf_index)
                task_costs.append(min(cost, max_task_cost))

            # If there are more uncarried requests than free agents, retain
            # an explicit cost for each unassigned request.
            for shelf_index in range(len(uncarried_requested)):
                if shelf_index not in assigned_shelves:
                    task_costs.append(max_task_cost)

        if not task_costs:
            return 0.0

        # Higher potential means more progress. Keeping Phi non-negative
        # also makes an unproductive stationary step receive a small
        # negative shaping term when gamma < 1.
        normalized_progress = [
            1.0 - min(max(cost / max_task_cost, 0.0), 1.0)
            for cost in task_costs
        ]
        progress = sum(normalized_progress) / len(normalized_progress)

        carried_fraction = (
            len(carried_requested) / max(1, len(requested_shelves))
        )

        raw_potential = (
            progress + self.carry_bonus * carried_fraction
        ) / (1.0 + self.carry_bonus)

        return float(min(max(raw_potential, 0.0), 1.0))
