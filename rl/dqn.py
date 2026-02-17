import numpy
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import random
import time
from rl.replay_buffer import ReplayBuffer
from rl.utils import encode_state


class DQN(nn.Module):
    def __init__(self, input_dim=81, output_dim=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, output_dim)
        )

    def forward(self, x):
        return self.net(x)


def train_dqn(
    env,
    episodes=5000,
    gamma=0.99,
    lr=1e-3,
    batch_size=64,
    buffer_size=50000,
    epsilon_start=1.0,
    epsilon_min=0.005,
    epsilon_decay=0.996,
    target_update=500,
    max_steps=100,
):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    policy_net = DQN().to(device)
    target_net = DQN().to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=lr)
    replay_buffer = ReplayBuffer(buffer_size)

    epsilon = epsilon_start
    total_steps = 0
    successes = 0
    start_time = time.time()

    for ep in range(episodes):
        obs, _ = env.reset()
        state = encode_state(tuple(obs))
        state_t = torch.tensor(state, dtype=torch.float32, device=device)

        for step in range(max_steps):
            total_steps += 1

            # ε-greedy action
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    action = policy_net(state_t).argmax().item()

            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            next_state = encode_state(tuple(next_obs))
            replay_buffer.push(state, action, reward, next_state, done)

            state = next_state
            state_t = torch.tensor(state, dtype=torch.float32, device=device)

            if done:
                if terminated:
                    successes += 1
                break

            # Learning step
            if len(replay_buffer) >= batch_size:
                states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)

                states = numpy.array(states)
                next_states = numpy.array(next_states)
                states = torch.tensor(states, dtype=torch.float32, device=device)
                actions = torch.tensor(actions, dtype=torch.long, device=device)
                rewards = torch.tensor(rewards, dtype=torch.float32, device=device)
                next_states = torch.tensor(next_states, dtype=torch.float32, device=device)
                dones = torch.tensor(dones, dtype=torch.float32, device=device)

                q_values = policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

                with torch.no_grad():
                    max_next_q = target_net(next_states).max(1)[0]
                    targets = rewards + gamma * max_next_q * (1 - dones)

                loss = F.mse_loss(q_values, targets)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # Target network update
            if total_steps % target_update == 0:
                target_net.load_state_dict(policy_net.state_dict())

        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        if (ep + 1) % 50 == 0:
            print(
                f"Episode {ep+1}/{episodes} | "
                f"Epsilon={epsilon:.3f} | "
                f"Successes={successes}"
            )

    return policy_net, {
        "training_time": time.time() - start_time,
        "successes": successes,
    }


def show_dqn_solution(env, model, max_steps=50):
    obs, _ = env.reset()
    state = tuple(obs)
    # env.state = tuple([1, 8, 3, 0, 4, 5, 2, 7, 6])
    # state = env.state

    path_states = [numpy.array(state, dtype=int)]
    path_actions = []

    inverse = {0: 1, 1: 0, 2: 3, 3: 2}
    prev_action = None

    for _ in range(max_steps):
        state_tensor = torch.tensor(
            encode_state(state),
            dtype=torch.float32
        ).unsqueeze(0)

        with torch.no_grad():
            q = model(state_tensor).cpu().numpy().squeeze()

        for a in range(4):
            if not env.is_valid_action(state, a):
                q[a] = -numpy.inf

        if prev_action is not None:
            q[inverse[prev_action]] = -numpy.inf

        max_q = numpy.max(q)
        best_actions = numpy.where(q == max_q)[0]
        action = int(numpy.random.choice(best_actions))

        prev_action = action

        obs, _, terminated, truncated, _ = env.step(action)
        next_state = tuple(obs)

        path_actions.append(action)
        path_states.append(numpy.array(next_state, dtype=int))

        state = next_state

        if terminated or truncated:
            break

    return path_states, path_actions


def evaluate_dqn(env, model, episodes=100, max_steps=100):
    device = next(model.parameters()).device
    successes = 0
    steps_list = []

    for _ in range(episodes):
        obs, _ = env.reset()
        puzzle_state = tuple(obs)

        nn_state = torch.tensor(
            encode_state(puzzle_state),
            dtype=torch.float32,
            device=device
        )

        for step in range(max_steps):
            with torch.no_grad():
                q = model(nn_state.unsqueeze(0)).cpu().numpy().squeeze()

            for a in range(4):
                if not env.is_valid_action(puzzle_state, a):
                    q[a] = -numpy.inf

            max_q = numpy.max(q)
            best_actions = numpy.where(q == max_q)[0]
            action = int(numpy.random.choice(best_actions))

            obs, _, terminated, truncated, _ = env.step(action)
            puzzle_state = tuple(obs)

            nn_state = torch.tensor(
                encode_state(puzzle_state),
                dtype=torch.float32,
                device=device
            )

            if terminated:
                successes += 1
                steps_list.append(step + 1)
                break
            if truncated:
                break

    return successes, steps_list

