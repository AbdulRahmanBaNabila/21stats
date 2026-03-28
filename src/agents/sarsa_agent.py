"""
sarsa_agent.py — On-policy TD(0): SARSA and Expected SARSA.

SARSA update:
    Q(s,a) ← Q(s,a) + α [r + γ Q(s',a') − Q(s,a)]
    where a' is drawn from the current ε-greedy policy.

Expected SARSA update:
    Q(s,a) ← Q(s,a) + α [r + γ Σ_{a'} π(a'|s') Q(s',a') − Q(s,a)]
    (reduces variance relative to SARSA).
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from src.agents.base_agent import TabularAgent
from src.env.rules import NUM_ACTIONS


class SARSAAgent(TabularAgent):
    """On-policy TD(0) — SARSA."""

    def __init__(
        self,
        name: str = "sarsa",
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.9999995,
    ) -> None:
        super().__init__(name, gamma, epsilon_start, epsilon_end, epsilon_decay)
        self.alpha = alpha
        self._last: Optional[Tuple] = None  # (state, action) from previous step

    def reset_episode(self) -> None:
        super().reset_episode()
        self._last = None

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
            # SARSA: next action sampled from current policy.
            next_action = self.epsilon_greedy(next_state, list(range(self.NUM_ACTIONS)))
            target = reward + self.gamma * self._q(next_state)[next_action]
        self._q(state)[action] += self.alpha * (target - q_sa)

    def on_episode_end(self) -> None:
        self._episode_buffer.clear()
        self._last = None


class ExpectedSARSAAgent(TabularAgent):
    """
    Expected SARSA — replaces the sample next-action with the expectation
    under the ε-greedy policy, which typically converges faster.
    """

    def __init__(
        self,
        name: str = "expected_sarsa",
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.9999995,
    ) -> None:
        super().__init__(name, gamma, epsilon_start, epsilon_end, epsilon_decay)
        self.alpha = alpha

    def _expected_q(self, state: Tuple, valid_actions: List[int]) -> float:
        """Compute Σ_{a'} π(a'|s') Q(s',a') under current ε-greedy."""
        q = self._q(state)
        n = len(valid_actions)
        best = max(valid_actions, key=lambda a: q[a])
        # ε-greedy probability for each action.
        exp_val = 0.0
        for a in valid_actions:
            prob = self.epsilon / n
            if a == best:
                prob += 1.0 - self.epsilon
            exp_val += prob * q[a]
        return exp_val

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
            exp = self._expected_q(next_state, list(range(self.NUM_ACTIONS)))
            target = reward + self.gamma * exp
        self._q(state)[action] += self.alpha * (target - q_sa)

    def on_episode_end(self) -> None:
        self._episode_buffer.clear()
