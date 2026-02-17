from envs.eight_puzzle_env import EightPuzzleEnv
from rl.q_learning import q_learning, evaluate_policy, show_q_learning

env = EightPuzzleEnv()

Q, stats = q_learning(
    env,
    episodes=10000,
    alpha=0.1,
    gamma=0.99,
    epsilon=1.0,
    epsilon_decay=0.9995,
)

if __name__ == '__main__':
    print("Training time:", stats["training_time"])
    print("Solved episodes:", stats["successes"])
    # print(Q)
    # print("stats: ", stats)
    print(evaluate_policy(env, Q))
    show_q_learning(env, Q, 50)
