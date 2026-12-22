"""Grid-based shortest-path planning for the RWARE warehouse."""

from __future__ import annotations

from collections import deque
from typing import Iterable, Optional

from rware.warehouse import Action, Direction


Coord = tuple[int, int]  # (x, y)


def _neighbors(pos: Coord) -> Iterable[Coord]:
    x, y = pos
    # Deterministic order: up, right, down, left.
    yield (x, y - 1)
    yield (x + 1, y)
    yield (x, y + 1)
    yield (x - 1, y)


def bfs_path(
    base,
    start: Coord,
    goal: Coord,
    *,
    carrying: bool = False,
    excluded_shelf_id: Optional[int] = None,
    avoid_agents: bool = True,
) -> Optional[list[Coord]]:
    """Return a shortest path including start and goal, or None if unreachable.

    RWARE coordinates are (x, y), while its grid arrays are indexed [y, x].
    Unloaded robots may enter shelf cells. Loaded robots may not enter cells
    occupied by stationary shelves, except the carried shelf itself.
    """
    height, width = base.grid_size
    if not (0 <= start[0] < width and 0 <= start[1] < height):
        return None
    if not (0 <= goal[0] < width and 0 <= goal[1] < height):
        return None
    if start == goal:
        return [start]

    queue = deque([start])
    parent: dict[Coord, Optional[Coord]] = {start: None}

    while queue:
        current = queue.popleft()
        for nxt in _neighbors(current):
            x, y = nxt
            if not (0 <= x < width and 0 <= y < height):
                continue
            if nxt in parent:
                continue

            if carrying:
                shelf_id = int(base.grid[1, y, x])
                if shelf_id and shelf_id != excluded_shelf_id:
                    continue

            if avoid_agents:
                agent_id = int(base.grid[0, y, x])
                if agent_id and nxt != start:
                    continue

            parent[nxt] = current
            if nxt == goal:
                path = [goal]
                cursor = current
                while cursor is not None:
                    path.append(cursor)
                    cursor = parent[cursor]
                path.reverse()
                return path
            queue.append(nxt)

    return None


def direction_for_step(current: Coord, following: Coord) -> Direction:
    """Convert an adjacent coordinate pair into an RWARE direction."""
    dx = following[0] - current[0]
    dy = following[1] - current[1]
    mapping = {
        (0, -1): Direction.UP,
        (0, 1): Direction.DOWN,
        (-1, 0): Direction.LEFT,
        (1, 0): Direction.RIGHT,
    }
    try:
        return mapping[(dx, dy)]
    except KeyError as exc:
        raise ValueError(
            f"Path contains non-adjacent positions: {current} -> {following}"
        ) from exc


def action_toward_direction(current: Direction, target: Direction) -> Action:
    """Choose one turn or FORWARD action using RWARE's direction convention."""
    if current == target:
        return Action.FORWARD

    # RWARE Direction enum values are not in clockwise order.
    clockwise = [Direction.UP, Direction.RIGHT, Direction.DOWN, Direction.LEFT]
    current_index = clockwise.index(current)
    target_index = clockwise.index(target)
    right_turns = (target_index - current_index) % 4
    left_turns = (current_index - target_index) % 4

    # Resolve a 180-degree tie consistently with a RIGHT turn.
    return Action.RIGHT if right_turns <= left_turns else Action.LEFT


def action_from_path(agent, path: Optional[list[Coord]]) -> Action:
    """Return the next primitive action along a path."""
    if path is None or len(path) < 2:
        return Action.NOOP
    current = (int(agent.x), int(agent.y))
    following = path[1]
    target_direction = direction_for_step(current, following)
    return action_toward_direction(agent.dir, target_direction)
