def misplaced(state, goal):
    return sum(1 for i in range(9) if state[i] != 0 and state[i] != goal[i])
