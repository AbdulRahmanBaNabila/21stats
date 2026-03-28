"""
monte_carlo_agent.py — First-visit and Every-visit Monte Carlo Control.

MC updates the Q-table only at episode end using discounted returns.
Exploration is ε-greedy (soft policy).

First-visit MC: update only the FIRST occurrence of (s,a) per episode.
Every-visit MC: update ALL occurrences of (s,a) per episode.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.agents.base_agent import TabularAgent


class MonteCarloAgent(TabularAgent):
    """
    On-policy first-visit (or every-visit) MC control.

    The agent buffers transitions during the episode via the default
    update() implementation inherited from BaseAgent, then processes
    them all in on_episode_end().
    """

    def __init__(
        self,
        name: str = "monte_carlo",
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.9999995,
        first_visit: bool = True,
    ) -> None:
        super().__init__(name, gamma, epsilon_start, epsilon_end, epsilon_decay)
        self.first_visit = first_visit
        # Incremental mean tracking: N[s,a] counts visits.
        self.N: Dict[Tuple, np.ndarray] = {}

    def _n(self, state: Tuple) -> np.ndarray:
        if state not in self.N:
            self.N[state] = np.zeros(self.NUM_ACTIONS)
        return self.N[state]

    # MC does NOT update online — disable step-level update.
    def update(
        self,
        state: Tuple,
        action: int,
        reward: float,
        next_state: Optional[Tuple],
        done: bool,
    ) -> None:
        self._episode_buffer.append((state, action, reward))

    def on_episode_end(self) -> None:
        """
        Compute discounted returns and update Q using incremental mean.
        """
        trajectory = self._episode_buffer
        if not trajectory:
            return

        # Compute returns G_t for each step (backwards).
        G = 0.0
        returns: List[Tuple[Tuple, int, float]] = []
        for state, action, reward in reversed(trajectory):
            G = reward + self.gamma * G
            returns.append((state, action, G))

        if self.first_visit:
            seen: set = set()

        for state, action, G in reversed(returns):
            key = (state, action)
            if self.first_visit:
                if key in seen:
                    continue
                seen.add(key)

            n = self._n(state)
            n[action] += 1
            # Incremental mean update: Q ← Q + (G - Q) / N
            self._q(state)[action] += (G - self._q(state)[action]) / n[action]

        self._episode_buffer.clear()
        self.step_epsilon()
