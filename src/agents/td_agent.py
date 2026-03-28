"""
td_agent.py — SARSA(λ): TD with eligibility traces.

SARSA(λ) generalises between TD(0) (λ=0) and MC (λ=1) using
eligibility traces e(s,a) that decay at rate γλ after each step.

Update rule:
    δ_t  = r + γ Q(s',a') − Q(s,a)
    e(s,a) ← γλ e(s,a) + 1   (accumulating traces)
    Q(s,a) ← Q(s,a) + α δ_t e(s,a)  for all (s,a)
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Optional, Tuple

import numpy as np

from src.agents.base_agent import TabularAgent


class TDLambdaAgent(TabularAgent):
    """
    SARSA(λ) with accumulating eligibility traces.

    Parameters
    ----------
    lambda_ : trace decay rate ∈ [0, 1].
               0 → equivalent to SARSA (TD(0))
               1 → approaches Monte Carlo
    """

    def __init__(
        self,
        name: str = "td_lambda",
        alpha: float = 0.1,
        gamma: float = 0.99,
        lambda_: float = 0.9,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.9999995,
    ) -> None:
        super().__init__(name, gamma, epsilon_start, epsilon_end, epsilon_decay)
        self.alpha = alpha
        self.lambda_ = lambda_

        # Eligibility trace table: same shape as Q.
        self.E: Dict[Tuple, np.ndarray] = {}

    def _e(self, state: Tuple) -> np.ndarray:
        if state not in self.E:
            self.E[state] = np.zeros(self.NUM_ACTIONS)
        return self.E[state]

    def reset_episode(self) -> None:
        """Zero all eligibility traces at episode start."""
        super().reset_episode()
        self.E.clear()

    def update(
        self,
        state: Tuple,
        action: int,
        reward: float,
        next_state: Optional[Tuple],
        done: bool,
    ) -> None:
        # Compute TD error.
        q_sa = self._q(state)[action]
        if done or next_state is None:
            next_q = 0.0
        else:
            next_action = self.epsilon_greedy(next_state, list(range(self.NUM_ACTIONS)))
            next_q = self._q(next_state)[next_action]

        delta = reward + self.gamma * next_q - q_sa

        # Increment trace for current (s, a).
        self._e(state)[action] += 1.0

        # Update all visited (s, a) pairs proportional to their traces.
        for s, e_vals in self.E.items():
            self._q(s)[:] += self.alpha * delta * e_vals
            e_vals *= self.gamma * self.lambda_

    def on_episode_end(self) -> None:
        self._episode_buffer.clear()
        self.E.clear()  # reset traces for next episode
