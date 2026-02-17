import heapq
import time
from typing import Any, Callable, Dict, List, Tuple


def astar(
        start_state: Any,
        is_goal: Callable[[Any], bool],
        successors: Callable[[Any], List[Tuple[int, Any]]],
        heuristic: Callable[[Any], float],
):

    start_time = time.time()

    open_heap = []
    heapq.heappush(open_heap, (heuristic(start_state), 0, start_state))

    came_from: Dict[Any, Tuple[Any, int]] = {}
    g_cost: Dict[Any, float] = {start_state: 0}

    nodes_expanded = 0
    closed_set = set()

    while open_heap:
        f, g, state = heapq.heappop(open_heap)

        if state in closed_set:
            continue

        closed_set.add(state)
        nodes_expanded += 1

        if is_goal(state):
            execution_time = time.time() - start_time
            path = reconstruct_path(came_from, state)
            return {
                "path": path,
                "path_length": len(path),
                "nodes_expanded": nodes_expanded,
                "execution_time": execution_time,
            }

        for action, next_state in successors(state):
            tentative_g = g + 1

            if next_state in closed_set:
                continue

            if tentative_g < g_cost.get(next_state, float("inf")):
                g_cost[next_state] = tentative_g
                f_cost = tentative_g + heuristic(next_state)
                heapq.heappush(open_heap, (f_cost, tentative_g, next_state))
                came_from[next_state] = (state, action)

    return None


ACTION_MAP = {
    0: "U",
    1: "D",
    2: "L",
    3: "R",
}


def reconstruct_path(
        came_from: Dict[Any, Tuple[Any, int]],
        goal_state: Any,
) -> list[str]:
    path = []
    current = goal_state
    while current in came_from:
        current, action = came_from[current]
        path.append(ACTION_MAP[action])

    return path[::-1]
