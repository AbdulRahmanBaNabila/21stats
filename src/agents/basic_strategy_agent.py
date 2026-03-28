"""
basic_strategy_agent.py — Deterministic basic-strategy agent.

Acts as a fixed-policy baseline and as the starting point for
warm-starting RL agents in Experiments 2 & 3.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from src.agents.base_agent import BaseAgent
from src.env.rules import valid_actions as compute_valid_actions
from src.utils.strategy_table import basic_strategy_action


class BasicStrategyAgent(BaseAgent):
    """
    Plays perfect basic strategy with no randomness.
    Implements no learning — update() and on_episode_end() are no-ops.
    """

    def __init__(self, name: str = "basic_strategy") -> None:
        super().__init__(name)

    def select_action(self, state: Tuple, valid_actions: List[int]) -> int:
        action = basic_strategy_action(state)
        # Fall back to HIT if the strategy recommends an action not available
        # (e.g., DOUBLE after split when not allowed).
        if action not in valid_actions:
            from src.env.rules import HIT, STAND
            action = HIT if HIT in valid_actions else STAND
        return action

    def update(self, state, action, reward, next_state, done) -> None:
        pass  # no learning

    def on_episode_end(self) -> None:
        pass

    def get_strategy_table(self) -> Dict[Tuple, int]:
        """Return the hard-coded basic strategy as a policy dict."""
        from src.utils.strategy_table import _DEALER_UPCARD_ORDER
        policy = {}
        for dealer_val in _DEALER_UPCARD_ORDER:
            for player_total in range(4, 22):
                for usable_ace in (False, True):
                    state = (dealer_val, player_total, usable_ace)
                    policy[state] = basic_strategy_action(state)
        return policy
