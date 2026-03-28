"""
q_learning_agent.py — Off-policy Q-Learning and Double Q-Learning.

Q-Learning update (off-policy TD):
    Q(s,a) ← Q(s,a) + α [r + γ max_a' Q(s',a') − Q(s,a)]

Double Q-Learning splits the max-operator and evaluation into two separate
tables (QA, QB) to reduce maximisation bias.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from src.agents.base_agent import TabularAgent


class QLearningAgent(TabularAgent):
    """Standard off-policy Q-Learning with ε-greedy exploration."""

    def __init__(
        self,
        name: str = "q_learning",
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.9999995,
    ) -> None:
        super().__init__(name, gamma, epsilon_start, epsilon_end, epsilon_decay)
        self.alpha = alpha

    def update(
        self,
        state: Tuple,
        action: int,
        reward: float,
        next_state: Optional[Tuple],
        done: bool,
    ) -> None:
        q_sa = self._q(state)[action]
        if done or next_state is None:
            target = reward
        else:
            target = reward + self.gamma * np.max(self._q(next_state))
        self._q(state)[action] += self.alpha * (target - q_sa)

    def on_episode_end(self) -> None:
        self._episode_buffer.clear()


class DoubleQLearningAgent(TabularAgent):
    """
    Double Q-Learning — maintains two independent Q-tables (QA, QB).

    At each update, one table selects the greedy action, the other evaluates it.
    """

    def __init__(
        self,
        name: str = "double_q_learning",
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.9999995,
    ) -> None:
        super().__init__(name, gamma, epsilon_start, epsilon_end, epsilon_decay)
        self.alpha = alpha
        self.QB: Dict[Tuple, np.ndarray] = {}

    def _qb(self, state: Tuple) -> np.ndarray:
        if state not in self.QB:
            self.QB[state] = np.zeros(self.NUM_ACTIONS)
        return self.QB[state]

    def greedy_action(self, state: Tuple, valid_actions: List[int]) -> int:
        combined = self._q(state) + self._qb(state)
        return max(valid_actions, key=lambda a: combined[a])

    def update(
        self,
        state: Tuple,
        action: int,
        reward: float,
        next_state: Optional[Tuple],
        done: bool,
    ) -> None:
        if done or next_state is None:
            target_a = reward
            target_b = reward
        else:
            # QA selects, QB evaluates — and vice versa (coin flip).
            if np.random.random() < 0.5:
                best_a = int(np.argmax(self._q(next_state)))
                target_a = reward + self.gamma * self._qb(next_state)[best_a]
                best_b = int(np.argmax(self._qb(next_state)))
                target_b = reward + self.gamma * self._q(next_state)[best_b]
            else:
                best_b = int(np.argmax(self._qb(next_state)))
                target_a = reward + self.gamma * self._qb(next_state)[best_b]
                best_a = int(np.argmax(self._q(next_state)))
                target_b = reward + self.gamma * self._q(next_state)[best_a]

        self._q(state)[action] += self.alpha * (target_a - self._q(state)[action])
        self._qb(state)[action] += self.alpha * (target_b - self._qb(state)[action])

    def get_strategy_table(self) -> Dict[Tuple, int]:
        """Greedy policy from combined Q-tables."""
        states = set(self.Q.keys()) | set(self.QB.keys())
        policy = {}
        for s in states:
            combined = self._q(s) + self._qb(s)
            policy[s] = int(np.argmax(combined))
        return policy
