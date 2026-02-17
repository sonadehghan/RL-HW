from envs.eight_puzzle_env import EightPuzzleEnv
from rl.dqn import train_dqn, show_dqn_solution, evaluate_dqn

from search.astar import astar
env = EightPuzzleEnv()

if __name__ == '__main__':
    model, stats = train_dqn(env, episodes=2000, max_steps=150)
    successes, steps = evaluate_dqn(env, model)
    print("Success rate:", successes / 100)
    if len(steps) > 0:
        print("Average steps:", sum(steps) / len(steps))
    else:
        print("Average steps: N/A (no successful episodes)")

    print("______________________________________")
    path_states, path_actions = show_dqn_solution(env, model, 150)
    print(list(path_states))
    print(list(path_actions))
