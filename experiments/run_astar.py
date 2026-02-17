import numpy
from heuristics.manhattan import manhattan
from heuristics.misplaced import misplaced
from envs.eight_puzzle_env import EightPuzzleEnv
from search.astar import astar

env = EightPuzzleEnv()

# obs, _ = env.reset()  # random state
# obs = start_state_0 = tuple([4, 1, 3, 2, 8, 5, 0, 7, 6]) # easy
# obs = start_state_1 = tuple([8, 7, 3, 4, 0, 1, 5, 2, 6]) # hard
# obs = start_state_2 = tuple([6, 7, 2, 0, 3, 1, 4, 5, 8]) # very hard
obs = (1, 8, 3, 0, 4, 5, 2, 7, 6)

goal = env.goal_state

if __name__ == '__main__':
    obs = tuple(obs)
    print(obs)
    result_manhattan = astar(
        start_state=obs,
        is_goal=lambda s: s == goal,
        successors=lambda s: [
            (a, env.transition(s, a)) for a in range(4)
            if env.transition(s, a) != s
        ],
        heuristic=lambda s: manhattan(s, goal),
    )

    # obs = list(start_state)
    # print("{0} \n{1} \n{2} \n".format(obs[0:3], obs[3:6], obs[6:9]))
    print(obs)
    print("__________________________________\n")
    print("A* with heuristic: Manhattan")
    print("Path length:", result_manhattan["path_length"])
    print("Nodes expanded:", result_manhattan["nodes_expanded"])
    print("Execution time:", result_manhattan["execution_time"])
    print("Move sequence:", result_manhattan["path"])

    result_misplaced = astar(
        start_state=obs,
        is_goal=lambda s: s == goal,
        successors=lambda s: [
            (a, env.transition(s, a)) for a in range(4)
            if env.transition(s, a) != s
        ],
        heuristic=lambda s: misplaced(s, goal),
    )

    print("\nA* with heuristic: Misplaced")
    print("Path length:", result_misplaced["path_length"])
    print("Nodes expanded:", result_misplaced["nodes_expanded"])
    print("Execution time:", result_misplaced["execution_time"])
    print("Move sequence:", result_misplaced["path"])
