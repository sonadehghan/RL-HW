def show_dqn_solution(env, model, max_steps=50):
    obs, _ = env.reset()
    state = tuple(obs)

    path_states = [state]
    path_actions = []

    for _ in range(max_steps):
        state_tensor = torch.tensor(
            encode_state(state),
            dtype=torch.float32
        ).unsqueeze(0)

        with torch.no_grad():
            action = model(state_tensor).argmax().item()

        obs, _, terminated, truncated, _ = env.step(action)
        next_state = tuple(obs)

        path_actions.append(action)
        path_states.append(next_state)

        state = next_state

        if terminated or truncated:
            break

    return path_states, path_actions

if __name__ == '__main__':
    show_dqn_solution()