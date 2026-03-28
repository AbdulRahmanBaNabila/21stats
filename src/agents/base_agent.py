"""
base_agent.py — Abstract base class for all blackjack agents.

Every agent must implement:
  select_action(state, valid_actions) -> int
  update(...)                         -> None   (no-op for non-learning agents)
  on_episode_end(...)                 -> None   (episode-level updates, e.g. MC)
  reset_episode()                     -> None   (clear per-episode buffers)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple

import numpy as np


StateType = Tuple  # (dealer_upcard, player_total, usable_ace[, true_count_bin])


class BaseAgent(ABC):
    """
    Abstract blackjack agent.

    Parameters
    ----------
    name : identifier used in logs and plots.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self._episode_buffer: List[Tuple] = []  # (state, action, reward)

    # ── Core interface ─────────────────────────────────────────────────────────

    @abstractmethod
    def select_action(self, state: StateType, valid_actions: List[int]) -> int:
        """Choose an action for the given state."""

    def update(
        self,
        state: StateType,
        action: int,
        reward: float,
        next_state: Optional[StateType],
        done: bool,
    ) -> None:
        """
        Online (step-level) update.  Override in TD methods.
        Default: buffer the transition for MC / episode-end processing.
        """
        self._episode_buffer.append((state, action, reward))

    def on_episode_end(self) -> None:
        """
        Episode-level update.  Override in Monte Carlo agents.
        Called after the round is fully resolved.
        """
        self._episode_buffer.clear()

    def reset_episode(self) -> None:
        """Clear any per-episode state before a new hand."""
        self._episode_buffer.clear()

    # ── Serialisation ──────────────────────────────────────────────────────────

    def get_strategy_table(self) -> Optional[Dict]:
        """
        Return the agent's learned strategy as a dict keyed by state.
        Override in tabular agents.
        """
        return None

    def save(self, path: str) -> None:
        """Persist Q-table / policy to disk (numpy .npz or similar)."""
        raise NotImplementedError(f"{self.name}.save() not implemented")

    def load(self, path: str) -> None:
        """Load from disk."""
        raise NotImplementedError(f"{self.name}.load() not implemented")

    # ── Epsilon schedule helper ────────────────────────────────────────────────

    @staticmethod
    def decay_epsilon(
        epsilon: float,
        decay: float,
        minimum: float,
    ) -> float:
        return max(minimum, epsilon * decay)


class TabularAgent(BaseAgent, ABC):
    """
    Base for agents with a tabular Q / V representation.

    Stores Q-values in a dict-of-numpy-arrays for memory efficiency.
    """

    NUM_ACTIONS = 4  # STAND, HIT, DOUBLE, SPLIT

    def __init__(
        self,
        name: str,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.9999995,
    ) -> None:
        super().__init__(name)
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        # Q[state] -> np.ndarray of shape (NUM_ACTIONS,)
        self.Q: Dict[StateType, np.ndarray] = {}

    def _q(self, state: StateType) -> np.ndarray:
        if state not in self.Q:
            self.Q[state] = np.zeros(self.NUM_ACTIONS)
        return self.Q[state]

    def greedy_action(self, state: StateType, valid_actions: List[int]) -> int:
        q = self._q(state)
        # Among valid actions, pick the one with the highest Q-value.
        return max(valid_actions, key=lambda a: q[a])

    def epsilon_greedy(self, state: StateType, valid_actions: List[int]) -> int:
        if np.random.random() < self.epsilon:
            return np.random.choice(valid_actions)
        return self.greedy_action(state, valid_actions)

    def step_epsilon(self) -> None:
        self.epsilon = self.decay_epsilon(
            self.epsilon, self.epsilon_decay, self.epsilon_end
        )

    def select_action(self, state: StateType, valid_actions: List[int]) -> int:
        action = self.epsilon_greedy(state, valid_actions)
        self.step_epsilon()
        return action

    # ── Strategy table ─────────────────────────────────────────────────────────

    def get_strategy_table(self) -> Dict[StateType, int]:
        """Return greedy policy: state -> best action index."""
        return {s: int(np.argmax(q)) for s, q in self.Q.items()}

    # ── Persistence ────────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        import pickle
        with open(path, "wb") as f:
            import pickle
            pickle.dump({"Q": self.Q, "epsilon": self.epsilon}, f)

    def load(self, path: str) -> None:
        import pickle
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.Q = data["Q"]
        self.epsilon = data["epsilon"]
