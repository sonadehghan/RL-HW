import numpy as np


def encode_state(state):
    """
    state: tuple of length 9 with values 0..8
    return: numpy array of shape (81)
    """
    return np.eye(9)[list(state)].flatten()


CURRICULUM = [
    (0, 1000, 2, 4),
    (1000, 2000, 4, 8),
    (2000, 3000, 6, 12),
    (3000, 4000, 8, 16),
    (4000, 5000, 12, 20),
]
