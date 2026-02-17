import gymnasium as gym
import numpy
from gymnasium import spaces
import numpy as np
import pygame
from typing import Tuple, Optional
from heuristics.manhattan import manhattan

TILE_SIZE = 80
WINDOW_SIZE = TILE_SIZE * 3
BG_COLOR = (30, 30, 30)
TILE_COLOR = (200, 200, 200)
TEXT_COLOR = (20, 20, 20)


class EightPuzzleEnv(gym.Env):
    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 4
    }

    def __init__(self, render_mode: Optional[str] = None, max_steps=100):
        super().__init__()

        self.goal_state = (1, 2, 3,
                           4, 5, 6,
                           7, 8, 0)

        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(
            low=0, high=8, shape=(9,), dtype=np.int8
        )

        self.render_mode = render_mode
        self.max_steps = max_steps

        self.state = None
        self.steps = 0

        self.window = None
        self.clock = None
        self.font = None

    # ---------------- API ----------------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.state = self.goal_state
        for _ in range(np.random.randint(2, 12)):
            a = np.random.choice(self.get_valid_actions(self.state))
            self.state = self.transition(self.state, a)

        self.steps = 0

        if self.render_mode == "human":
            self._init_pygame()

        return np.array(self.state), {}

    # def q_reset(self, seed=None, options=None):
    #     super().reset(seed=seed)
    #
    #     self.state = self._generate_solvable_state()
    #     self.steps = 0
    #
    #     if self.render_mode == "human":
    #         self._init_pygame()
    #
    #     return np.array(self.state), {}

    # def reset_with_scramble(self, min_depth, max_depth, seed=None):
    #     super().reset(seed=seed)
    #
    #     self.state = self.goal_state
    #     depth = numpy.random.randint(min_depth, max_depth)
    #
    #     for _ in range(depth):
    #         action = numpy.random.choice(self.get_valid_actions(self.state))
    #         self.state = self.transition(self.state, action)
    #
    #     self.steps = 0
    #     return np.array(self.state), {}

    def step(self, action):
        self.steps += 1

        prev_state = self.state
        next_state = self.transition(self.state, action)

        if next_state == prev_state:
            reward = -5
            terminated = False
        else:
            self.state = next_state

            if self.state == self.goal_state:
                reward = +100
                terminated = True
            else:
                old_dist = manhattan(prev_state, self.goal_state)
                new_dist = manhattan(self.state, self.goal_state)
                reward = old_dist - new_dist
                terminated = False

        truncated = self.steps >= self.max_steps

        return (
            np.array(self.state, dtype=np.int8),
            reward,
            terminated,
            truncated,
            {}
        )

    def render(self):
        if self.render_mode == "human":
            self._render_human()
        elif self.render_mode == "rgb_array":
            return self._render_rgb_array()

    def close(self):
        if self.window is not None:
            pygame.quit()
            self.window = None

    # ---------------- Model-based API ----------------
    def transition(self, state: Tuple[int], action: int) -> Tuple[int]:
        idx = state.index(0)
        row, col = divmod(idx, 3)

        moves = {
            0: (-1, 0),  # UP
            1: (1, 0),  # DOWN
            2: (0, -1),  # LEFT
            3: (0, 1)  # RIGHT
        }

        dr, dc = moves[action]
        nr, nc = row + dr, col + dc

        if 0 <= nr < 3 and 0 <= nc < 3:
            new_idx = nr * 3 + nc
            s = list(state)
            s[idx], s[new_idx] = s[new_idx], s[idx]
            return tuple(s)

        return tuple(state)

    def is_goal(self, state: Tuple[int]) -> bool:
        return state == self.goal_state

    # ---------------- Rendering ----------------

    def _init_pygame(self):
        if self.window is None:
            pygame.init()
            self.window = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
            pygame.display.set_caption("8-Puzzle")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont(None, 48)

    def _render_human(self):
        self.window.fill(BG_COLOR)

        for i, tile in enumerate(self.state):
            if tile == 0:
                continue

            row, col = divmod(i, 3)
            rect = pygame.Rect(
                col * TILE_SIZE,
                row * TILE_SIZE,
                TILE_SIZE,
                TILE_SIZE
            )
            pygame.draw.rect(self.window, TILE_COLOR, rect)
            pygame.draw.rect(self.window, BG_COLOR, rect, 2)

            text = self.font.render(str(tile), True, TEXT_COLOR)
            text_rect = text.get_rect(center=rect.center)
            self.window.blit(text, text_rect)

        pygame.display.flip()
        self.clock.tick(self.metadata["render_fps"])

    def _render_rgb_array(self):
        self._init_pygame()
        self._render_human()
        return np.transpose(
            pygame.surfarray.array3d(self.window),
            axes=(1, 0, 2)
        )

    # ---------------- Utils ----------------
    def is_valid_action(self, state, action):
        prev_state = self.state
        next_state = self.transition(self.state, action)

        if next_state == prev_state:
            return False

        return True

    def get_valid_actions(self, state):
        actions = []
        for a in range(4):
            if self.is_valid_action(state, a):
                actions.append(a)
        return actions

    def _generate_solvable_state(self):
        while True:
            perm = np.random.permutation(9)
            if self._is_solvable(tuple(perm)):
                return tuple(perm)

    def _is_solvable(self, state):
        inv = 0
        arr = [x for x in state if x != 0]
        for i in range(len(arr)):
            for j in range(i + 1, len(arr)):
                if arr[i] > arr[j]:
                    inv += 1
        return inv % 2 == 0
