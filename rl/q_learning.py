import numpy as np
import random
from collections import defaultdict
import time
from rl.utils import CURRICULUM


def q_learning(
        env,
        episodes=10000,
        alpha=0.1,
        gamma=0.99,
        epsilon=1.0,
        epsilon_min=0.005,
        epsilon_decay=0.9995,
        max_steps=200,
):

    Q = defaultdict(lambda: np.zeros(env.action_space.n))

    stats = {
        "episode_lengths": [],
        "episode_rewards": [],
        "successes": 0,
        "training_time": 0.0,
    }

    start_time = time.time()

    for ep in range(episodes):

        # for (start, end, min_d, max_d) in CURRICULUM:
        #     if start <= ep < end:
        #         obs, _ = env.reset_with_scramble(min_d, max_d)
        #         break
        obs, _ = env.reset()
        state = tuple(obs)

        total_reward = 0
        steps = 0

        for _ in range(max_steps):
            steps += 1

            # ε-greedy action
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                action = int(np.argmax(Q[state]))

            next_obs, reward, terminated, truncated, _ = env.step(action)
            next_state = tuple(next_obs)

            total_reward += reward

            # Q-learning update
            best_next = np.max(Q[next_state])
            Q[state][action] += alpha * (
                    reward + gamma * best_next - Q[state][action]
            )

            state = next_state

            if terminated or truncated:
                if terminated:
                    stats["successes"] += 1
                break

        stats["episode_lengths"].append(steps)
        stats["episode_rewards"].append(total_reward)

        # ε decay
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        # Optional progress logging
        if (ep + 1) % 500 == 0:
            print(
                f"Episode {ep + 1}/{episodes} | "
                f"Epsilon: {epsilon:.3f} | "
                f"Successes: {stats['successes']}"
            )

    stats["training_time"] = time.time() - start_time
    return Q, stats


def evaluate_policy(env, Q, episodes=50, max_steps=50):
    successes = 0
    lengths = []

    for _ in range(episodes):
        obs, _ = env.reset()
        state = tuple(obs)

        for step in range(max_steps):
            if state in Q:
                q_values = Q[state].copy()

                for a in range(4):
                    if not env.is_valid_action(state, a):
                        q_values[a] = -np.inf

                action = int(np.argmax(q_values))
            else:
                action = np.random.choice(env.get_valid_actions(state))

            obs, _, terminated, truncated, _ = env.step(action)
            state = tuple(obs)

            if terminated:
                successes += 1
                lengths.append(step + 1)
                break

            if truncated:
                break

    print(sum(lengths)/len(lengths))
    return successes, lengths


def show_q_learning(env, Q, max_steps=50):
    path = []

    env.state = tuple([1, 8, 3, 0, 4, 5, 2, 7, 6])
    state = env.state

    for step in range(max_steps):
        if state in Q:
            q_values = Q[state].copy()
            for a in range(4):
                if not env.is_valid_action(state, a):
                    q_values[a] = -np.inf

            action = int(np.argmax(q_values))
        else:
            print(state)
            action = np.random.choice(env.get_valid_actions(state))

        path.append(action)
        obs, _, terminated, truncated, _ = env.step(action)
        state = tuple(obs)

        if terminated:
            print("length:", step+1)
            print("path:", path)
            print("state:", state)
            return

        if truncated:
            print("truncated!")
            print("path:", path)
            print("state:", state)
            return


# def evaluate_progressive(env, model):
#     results = {}
#
#     for depth in [4, 8, 12, 16]:
#         successes = 0
#         for _ in range(50):
#             obs, _ = env.reset_with_scramble(depth, depth)
#             if run_episode(env, model, obs):
#                 successes += 1
#         results[depth] = successes / 50
#
#     return results
