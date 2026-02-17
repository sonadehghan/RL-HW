def manhattan(state, goal):
    dist = 0
    state = list(state)
    for tile in range(1, 9):
        i = state.index(tile)
        g = goal.index(tile)
        dist += abs(i // 3 - g // 3) + abs(i % 3 - g % 3)
    return dist
